import { APP_CONFIG } from './apiClient';
import { getAccessToken, getPublicRuntimeConfig } from './auth';
import type { AiEvalResult, DialogueQaGroup, DialogueTurn, PronunciationScores } from './types';

export const DEFAULT_LLM_ENDPOINT = APP_CONFIG.DEFAULT_LLM_ENDPOINT || 'https://api.deepseek.com/chat/completions';
export const DEFAULT_LLM_MODEL = APP_CONFIG.DEFAULT_LLM_MODEL || 'deepseek-flash';
export const DEFAULT_LOCAL_API_URL = '/gpu';

export function resolveEffectiveGpuUrl(dbApiUrl?: string | null): string {
  const configuredLocal = (APP_CONFIG.SPEAKAI_API_URL || '').trim().replace(/\/+$/, '');
  const dbClean = (dbApiUrl || '').trim().replace(/\/+$/, '');
  const fallbackLocal = configuredLocal || DEFAULT_LOCAL_API_URL;
  if (!dbClean || dbClean.includes('trycloudflare.com')) {
    return fallbackLocal;
  }
  return dbClean;
}

let cachedRuntimeUrls: {
  apiUrl: string;
  llmApiUrl: string;
  llmModel: string;
} = {
  apiUrl: resolveEffectiveGpuUrl(),
  llmApiUrl: DEFAULT_LLM_ENDPOINT,
  llmModel: DEFAULT_LLM_MODEL,
};

let runtimePromise: Promise<void> | null = null;

export async function syncLlmConfigFromSupabase(force = false): Promise<{
  apiUrl: string;
  llmApiUrl: string;
  llmModel: string;
}> {
  if (typeof localStorage !== 'undefined') {
    localStorage.removeItem('speakai_llm_key');
  }
  if (!force && cachedRuntimeUrls.llmApiUrl && cachedRuntimeUrls.llmModel && !runtimePromise) {
    if (cachedRuntimeUrls.apiUrl) return cachedRuntimeUrls;
  }
  if (!runtimePromise || force) {
    runtimePromise = (async () => {
      try {
        const data = await getPublicRuntimeConfig();
        if (data) {
          const endpoint = (
            data.llm_api_url ||
            cachedRuntimeUrls.llmApiUrl ||
            DEFAULT_LLM_ENDPOINT
          ).trim();
          const model = (
            data.llm_model ||
            cachedRuntimeUrls.llmModel ||
            DEFAULT_LLM_MODEL
          ).trim();
          cachedRuntimeUrls = {
            apiUrl: resolveEffectiveGpuUrl(data.api_url),
            llmApiUrl: endpoint,
            llmModel: model,
          };
        }
      } catch (err) {
        console.warn('Lỗi lấy cấu hình AI Evaluator từ máy chủ:', err);
      } finally {
        runtimePromise = null;
      }
    })();
  }
  await runtimePromise;
  return cachedRuntimeUrls;
}

export function setRuntimeGpuUrl(apiUrl: string) {
  cachedRuntimeUrls = {
    ...cachedRuntimeUrls,
    apiUrl: apiUrl.trim().replace(/\/+$/, ''),
  };
}

interface CallAiProxyParams {
  action: 'eval_answer' | 'eval_conversation';
  messages: Array<{ role: 'system' | 'user'; content: unknown }>;
  temperature?: number;
  gpuUrlFallback?: string;
}

async function callAiProxy({ action, messages, temperature = 0.0, gpuUrlFallback }: CallAiProxyParams) {
  const token = await getAccessToken();
  if (!token) {
    throw new Error('Chưa đăng nhập hoặc phiên làm việc đã hết hạn.');
  }

  const runtime = await syncLlmConfigFromSupabase();
  const gpuBase = (gpuUrlFallback || runtime.apiUrl || '').trim().replace(/\/+$/, '');

  const headers = {
    'Content-Type': 'application/json',
    Authorization: `Bearer ${token}`,
  };
  const bodyJson = JSON.stringify({ action, messages, temperature });

  let res: Response | null = null;
  let shouldFallback = false;

  try {
    res = await fetch('/api/ai-eval', {
      method: 'POST',
      headers,
      body: bodyJson,
    });
    const contentType = (res.headers.get('content-type') || '').toLowerCase();
    if (
      res.status === 404 ||
      res.status === 405 ||
      res.status === 501 ||
      res.status === 503 ||
      (!contentType.includes('application/json') && res.status >= 400)
    ) {
      shouldFallback = true;
    }
  } catch (networkErr) {
    if (!gpuBase) throw networkErr;
    shouldFallback = true;
  }

  if (shouldFallback && gpuBase) {
    const gpuRes = await fetch(`${gpuBase}/ai_eval`, {
      method: 'POST',
      credentials: 'include',
      headers,
      body: bodyJson,
    });
    res = gpuRes;
  }

  if (!res) {
    throw new Error('Không thể kết nối tới dịch vụ chấm điểm AI.');
  }

  const payload = (await res.json().catch(() => null)) as {
    success?: boolean;
    content?: string;
    model?: string;
    error?: string;
    detail?: string;
  } | null;

  if (!res.ok || !payload?.success) {
    throw new Error(
      payload?.error || payload?.detail || 'Dịch vụ AI tạm thời không phản hồi. Vui lòng thử lại.',
    );
  }

  return payload;
}

function buildExaminerSystemPrompt(taskType = ''): string {
  if (taskType === 'read_aloud') {
    return `Giám khảo Read Aloud (PR đã đo sẵn, không chấm lại điểm/ngữ pháp). Trả JSON:
{"feedback_summary":"<2-3 câu VI nhận xét cụ thể điểm tốt và điểm cần cải thiện về ngắt nghỉ, trọng âm, ngữ điệu>","communication_tips":["<1-2 gợi ý luyện đọc cụ thể, ngắn gọn>"]}`;
  }

  return `Giám khảo IELTS Speaking chính thức (thang điểm thật 1.0-9.0, 1 chữ số thập phân; PR đã đo sẵn, không tính score_total).
QUY TẮC VĂN NÓI BẮT BUỘC: ĐÂY LÀ BẢN CHÉP LỜI VĂN NÓI (ASR TRANSCRIPT). TUYỆT ĐỐI KHÔNG bắt lỗi và KHÔNG nhận xét về viết hoa/viết thường, dấu câu (dấu chấm, dấu phẩy, dấu chấm hỏi, dấu ba chấm), khoảng trắng, dấu gạch nối đánh vần (S-O-P-H-I-A), hay cách viết số (8 vs eight).
KHÔNG quy từ đệm (uh, um, er, erm, hmm), lặp từ/lặp chữ hoặc tự sửa lời (ví dụ "I like like", "tur turco", "D-D-U-C") thành lỗi ngữ pháp trong grammar_errors — đó là lỗi độ trôi chảy (FC). Trong feedback_summary hãy nhận xét rõ về ngập ngừng/từ đệm/lặp từ nếu có.
CHỈ bắt lỗi ngữ pháp văn nói thật sự (thiếu mạo từ/số nhiều/động từ to-be, sai chia động từ, sai đại từ, dùng sai từ loại, thiếu chủ ngữ/động từ).
Mốc điểm IELTS Speaking thật:
- 2.0-3.0: không thành câu / từ đơn rời rạc / lạc đề.
- 3.0-4.5 (A1-A2): câu trả lời ngắn kiểu học thuộc (3-10 từ), ít mở rộng ý, ngập ngừng, từ vựng cơ bản lặp lại, câu đơn và còn lỗi ngữ pháp nền tảng.
- 5.0-6.0 (B1-B2): nói nhiều câu có lý do/ví dụ, từ vựng khá, bắt đầu dùng câu phức dù còn lỗi.
- 6.5-7.5 (B2+-C1): triển khai ý dài tự nhiên, từ vựng linh hoạt, nhiều câu phức chính xác.
- 8.0-9.0 (C1+-C2): trôi chảy, tự nhiên, chính xác gần như bản xứ.
grammar_errors: chỉ trích nguyên văn lỗi văn nói có thật trong A (không có lỗi -> []). Trả JSON:
{"fc":<1.0-9.0>,"lr":<1.0-9.0>,"gra":<1.0-9.0>,"relevance_level":"too_short"|"irrelevant"|"partially_relevant"|"relevant"|"excellent","grammar_errors":[{"error_text":"...","fix":"...","explanation":"<ngắn VI>"}],"feedback_summary":"<2-3 câu VI nhận xét cụ thể điểm mạnh, độ trôi chảy/ngập ngừng, từ vựng và cấu trúc câu>","better_expression":"<1 câu mẫu tự nhiên, nâng band hơn>","communication_tips":["<1-2 lời khuyên cụ thể để cải thiện câu trả lời>"]}`;
}

export function getTaskSpecificRubric(taskType = ''): string {
  const normType = (taskType || '').trim().toLowerCase();

  switch (normType) {
    case 'read_aloud':
      return 'Read Aloud: chỉ nhận xét ngắt nghỉ (pausing), trọng âm và ngữ điệu.';
    case 'picture_description':
      return 'Picture Description: đối chiếu trực tiếp ảnh đính kèm; trừ mạnh fc nếu tả sai chi tiết trong ảnh; kiểm tra hiện tại tiếp diễn, giới từ vị trí, There is/are.';
    case 'short_qa':
      return 'Short Q&A: trả lời trực diện Wh-question, ưu tiên có mở rộng lý do/ví dụ, đúng thì hiện tại đơn.';
    case 'information_qa':
      return 'Information Q&A: đối chiếu dữ liệu đã cho; nếu sai ngày/giờ/địa điểm/giá thì fc <= 4.0.';
    case 'description':
      return 'Description: miêu tả cụ thể bằng tính từ, mệnh đề quan hệ và chia thì nhất quán.';
    case 'experience_future':
      return 'Experience/Future: kiểm soát đúng thì Quá khứ (trải nghiệm) hoặc Tương lai (kế hoạch), trình tự rõ.';
    case 'opinion':
      return 'Opinion: nêu rõ lập trường + luận cứ/ví dụ + từ nối lập luận.';
    case 'problem_solution':
      return 'Problem/Solution: nêu rõ vấn đề + giải pháp khả thi + câu điều kiện/modal verbs.';
    case 'long_turn':
      return 'Long Turn (Cue Card): bao quát đủ ý gợi ý, bố cục 3 phần, dùng discourse markers.';
    case 'discussion':
      return 'Discussion: góc nhìn xã hội đa chiều, từ vựng B2/C1 và cấu trúc câu phức.';
    default:
      return '';
  }
}

function clampScore(val: unknown, min = 0, max = 10): number {
  const num = Number(val);
  if (Number.isNaN(num)) return 5.0;
  return Math.round(Math.max(min, Math.min(max, num)) * 10) / 10;
}

function roundToTenth(val: unknown, min = 1.0, max = 9.0): number {
  const num = Number(val);
  if (Number.isNaN(num)) return 4.0;
  const clamped = Math.max(min, Math.min(max, num));
  return Math.round(clamped * 10) / 10;
}

const SPOKEN_NUMBER_WORDS: Record<string, string> = {
  zero: '0', one: '1', two: '2', three: '3', four: '4', five: '5',
  six: '6', seven: '7', eight: '8', nine: '9', ten: '10',
  eleven: '11', twelve: '12', thirteen: '13', fourteen: '14', fifteen: '15',
  sixteen: '16', seventeen: '17', eighteen: '18', nineteen: '19', twenty: '20',
};

const FORMATTING_COMPLAINT_RE =
  /(viết\s*hoa|chữ\s*hoa|viết\s*thường|dấu\s*câu|dấu\s*chấm|dấu\s*phẩy|dấu\s*hỏi|dấu\s*chấm\s*than|dấu\s*gạch\s*nối|dấu\s*ba\s*chấm|khoảng\s*trắng|capitaliz|uppercase|lowercase|punctuation|hyphen|question\s*mark|period|full\s*stop|comma)/i;

const FILLER_TOKENS = new Set(['uh', 'um', 'er', 'erm', 'hmm', 'mm', 'ah', 'oh']);

function stripDisfluenciesForCompare(normText: string): string {
  const toks = normText.split(/\s+/).filter(Boolean).filter((t) => !FILLER_TOKENS.has(t));
  const dedup: string[] = [];
  for (const tok of toks) {
    if (dedup.length === 0 || dedup[dedup.length - 1] !== tok) {
      dedup.push(tok);
    }
  }
  return dedup.join(' ');
}

function normalizeSpokenForCompare(text: string): string {
  return (text || '')
    .toLowerCase()
    .replace(/[’‘`´]/g, "'")
    .replace(/[^a-z0-9'\s]+/g, ' ')
    .split(/\s+/)
    .filter(Boolean)
    .map((tok) => SPOKEN_NUMBER_WORDS[tok] ?? tok)
    .join(' ');
}

export function filterSpokenGrammarErrors(
  errors: unknown,
  dialogueTurns?: DialogueTurn[],
): NonNullable<AiEvalResult['grammar_errors']> {
  if (!Array.isArray(errors)) return [];
  const teacherTurnIndices = new Set<number>();
  if (Array.isArray(dialogueTurns)) {
    dialogueTurns.forEach((t, idx) => {
      if (t.role === 'teacher' || t.speaker === 'Teacher') {
        teacherTurnIndices.add(idx + 1);
      }
    });
  }

  const out: NonNullable<AiEvalResult['grammar_errors']> = [];
  for (const raw of errors) {
    if (!raw || typeof raw !== 'object') continue;
    const item = raw as { turn_index?: number; error_text?: string; fix?: string; explanation?: string };
    if (item.turn_index != null && teacherTurnIndices.has(Number(item.turn_index))) {
      continue;
    }
    const errText = String(item.error_text || '').trim();
    const fixText = String(item.fix || '').trim();
    const expl = String(item.explanation || '').trim();
    if (!errText || !fixText) continue;

    const normErr = normalizeSpokenForCompare(errText);
    const normFix = normalizeSpokenForCompare(fixText);
    // Drop pure capitalization / punctuation / spacing / hyphen / digit-formatting diffs
    if (normErr && normErr === normFix) continue;
    // Drop pure filler removals (uh/um/er/hmm) and pure word/letter repetition dedups (belong in FC, not GRA)
    const disflErr = stripDisfluenciesForCompare(normErr);
    const disflFix = stripDisfluenciesForCompare(normFix);
    if (disflErr && disflErr === disflFix) continue;
    // Drop explanations that only complain about capitalization/punctuation unless words clearly changed in grammar
    if (FORMATTING_COMPLAINT_RE.test(expl) && normErr.replace(/\s+/g, '') === normFix.replace(/\s+/g, '')) {
      continue;
    }
    out.push({
      ...(item.turn_index != null ? { turn_index: Number(item.turn_index) } : {}),
      error_text: errText,
      fix: fixText,
      explanation: expl,
    });
  }
  return out;
}

export function calibrateTotalScoreWithContext(
  rawTotal: number,
  contextScore: number | null,
  grammarScore: number | null,
  lexicalScore: number | null = null,
  relevanceLevel = '',
  taskType = '',
): number {
  let total = Number(rawTotal);
  if (Number.isNaN(total)) total = 5.0;
  const ctx = Number(contextScore) || 0;
  void grammarScore;
  void lexicalScore;

  if (taskType === 'read_aloud') {
    return clampScore(total, 1.0, 9.0);
  }

  // Only cap overall score when the answer is genuinely off-topic / irrelevant (< 3.0)
  if (relevanceLevel === 'irrelevant' || (contextScore != null && ctx < 3.0)) {
    const ceiling = Math.min(3.5, Math.max(1.0, ctx + 0.8));
    if (total > ceiling) total = ceiling;
  }

  return clampScore(total, 1.0, 9.0);
}

function fallbackHeuristicEval({
  transcript,
  pronunciationScores,
  taskType = '',
}: {
  transcript: string;
  pronunciationScores: Partial<PronunciationScores>;
  taskType?: string;
}): AiEvalResult {
  const words = transcript.trim().split(/\s+/).filter(Boolean);
  const wordCount = words.length;
  if (wordCount === 0) {
    return {
      score_total: 1.0,
      score_pronunciation: 1.0,
      score_fluency_coherence: taskType === 'read_aloud' ? null : 1.0,
      score_lexical: taskType === 'read_aloud' ? null : 1.0,
      score_grammar: taskType === 'read_aloud' ? null : 1.0,
      score_context: taskType === 'read_aloud' ? null : 1.0,
      relevance_level: 'too_short',
      grammar_errors: [],
      feedback_summary: 'Không phát hiện giọng nói hợp lệ trong bản ghi âm.',
      better_expression: '',
      is_fallback: true,
    };
  }
  const rawPron = roundToTenth(
    pronunciationScores.p ??
    pronunciationScores.score_pronunciation ??
    pronunciationScores.accuracy ??
    pronunciationScores.total ??
    1.5,
  );

  if (taskType === 'read_aloud') {
    return {
      score_total: rawPron,
      score_pronunciation: rawPron,
      score_fluency_coherence: null,
      score_lexical: null,
      score_grammar: null,
      score_context: null,
      relevance_level: 'relevant',
      grammar_errors: [],
      feedback_summary: 'Đã hoàn thành đánh giá phát âm đọc to.',
      better_expression: '',
      is_fallback: true,
    };
  }

  // Prefer calibrated 4-pillar scores already computed by the Python backend (WavLM + Local NLP + DeepSeek)
  const hasBackend4Pillars =
    pronunciationScores.fc != null &&
    pronunciationScores.lr != null &&
    pronunciationScores.gra != null;

  const heuristicBase = wordCount <= 2 ? 1.8 : wordCount <= 4 ? 2.6 : 4.2;
  const scoreContext = hasBackend4Pillars
    ? roundToTenth(pronunciationScores.fc)
    : roundToTenth(pronunciationScores.fluency ?? heuristicBase);
  const scoreLexical = hasBackend4Pillars
    ? roundToTenth(pronunciationScores.lr)
    : roundToTenth(heuristicBase);
  const scoreGrammar = hasBackend4Pillars
    ? roundToTenth(pronunciationScores.gra)
    : roundToTenth(heuristicBase);

  const scoreTotal = clampScore((rawPron + scoreContext + scoreLexical + scoreGrammar) / 4, 1.0, 9.0);
  const relevance = wordCount <= 2 ? 'partially_relevant' : 'relevant';
  const summary =
    wordCount <= 2
      ? 'Câu trả lời còn ngắn, bạn nên mở rộng thành câu hoàn chỉnh.'
      : 'Đã đánh giá theo 4 tiêu chuẩn khảo thí IELTS (Phát âm, Mạch lạc, Từ vựng, Ngữ pháp).';

  return {
    score_total: scoreTotal,
    score_pronunciation: rawPron,
    score_fluency_coherence: scoreContext,
    score_lexical: scoreLexical,
    score_grammar: scoreGrammar,
    score_context: scoreContext,
    relevance_level: relevance,
    grammar_errors: [],
    feedback_summary: summary,
    better_expression: '',
    is_fallback: true,
  };
}

export async function evaluateAnswerWithLlm({
  questionText,
  partTitle = '',
  examType = 'general',
  taskType = '',
  referenceText = '',
  imageUrl = null,
  transcript = '',
  pronunciationScores = {},
  gpuUrlFallback = '',
  pauseInfo,
}: {
  questionText: string;
  partTitle?: string;
  examType?: string;
  taskType?: string;
  referenceText?: string;
  imageUrl?: string | null;
  transcript?: string;
  pronunciationScores?: Partial<PronunciationScores>;
  gpuUrlFallback?: string;
  pauseInfo?: {
    pause_count?: number;
    max_pause_sec?: number;
    pause_annotated?: string;
    speech_wpm?: number;
  };
}): Promise<AiEvalResult> {
  const runtime = await syncLlmConfigFromSupabase();
  const cleanTranscript = (transcript || '').trim();
  const acc = Number(pronunciationScores.p ?? pronunciationScores.score_pronunciation ?? pronunciationScores.accuracy) || 0;
  const flu = Number(pronunciationScores.fc ?? pronunciationScores.fluency) || 0;
  const pro = Number(pronunciationScores.prosodic) || acc;
  const rawPronTotal = roundToTenth(
    pronunciationScores.p ??
    pronunciationScores.score_pronunciation ??
    pronunciationScores.accuracy ??
    pronunciationScores.total ??
    0,
  );

  if (!cleanTranscript) {
    return {
      score_total: 1.0,
      score_grammar: 1.0,
      score_context: 1.0,
      relevance_level: 'too_short',
      grammar_errors: [],
      feedback_summary: 'Không phát hiện thấy âm thanh câu trả lời hoặc giọng nói quá nhỏ.',
      better_expression: '',
      is_fallback: false,
    };
  }

  const isPictureTask = taskType === 'picture_description' && Boolean(imageUrl);
  const metaParts = [examType.toUpperCase(), partTitle, taskType].filter(Boolean).join(' | ');
  const refLine = referenceText ? `\nRef: """${referenceText}"""` : '';
  const taskRubric = getTaskSpecificRubric(taskType);
  const rubricLine = taskRubric ? `\nRule: ${taskRubric}` : '';

  const pauseParts: string[] = [];
  if (pauseInfo?.pause_count && pauseInfo.pause_count > 0) {
    pauseParts.push(`pauses=${pauseInfo.pause_count}x (max ${(pauseInfo.max_pause_sec || 0).toFixed(1)}s)`);
  }
  if (pauseInfo?.speech_wpm && pauseInfo.speech_wpm > 0) {
    pauseParts.push(`wpm=${Math.round(pauseInfo.speech_wpm)}`);
  }
  const pauseMetaLine = pauseParts.length > 0 ? `\nTiming: ${pauseParts.join(', ')}` : '';
  const spokenTextForLlm =
    pauseInfo?.pause_annotated && pauseInfo.pause_annotated.includes('[pause')
      ? pauseInfo.pause_annotated
      : cleanTranscript;

  const userContentText = `[${metaParts}]
Q: "${questionText || 'N/A'}"${refLine}${rubricLine}
A: "${spokenTextForLlm}"${pauseMetaLine}
PR=${rawPronTotal.toFixed(1)}/9.0`;

  const userMessageContent = isPictureTask
    ? [
      { type: 'text', text: userContentText },
      { type: 'image_url', image_url: { url: imageUrl } },
    ]
    : userContentText;

  const systemPrompt = buildExaminerSystemPrompt(taskType);

  const runProxyEval = async (
    payloadContent: typeof userMessageContent,
  ): Promise<{ parsed: Record<string, unknown>; usedModel: string }> => {
    const data = await callAiProxy({
      action: 'eval_answer',
      messages: [
        { role: 'system', content: systemPrompt },
        { role: 'user', content: payloadContent },
      ],
      temperature: 0.0,
      gpuUrlFallback,
    });

    const rawContent = data.content || '';
    const usedModel = data.model || runtime.llmModel;

    try {
      const cleanJson = rawContent.replace(/```json/gi, '').replace(/```/g, '').trim();
      return {
        parsed: JSON.parse(cleanJson) as Record<string, unknown>,
        usedModel,
      };
    } catch {
      const match = rawContent.match(/\{[\s\S]*\}/);
      if (match) {
        return {
          parsed: JSON.parse(match[0]) as Record<string, unknown>,
          usedModel,
        };
      }
      throw new Error('Phản hồi từ AI không có cấu trúc JSON hợp lệ.');
    }
  };

  try {
    let evalResult: { parsed: Record<string, unknown>; usedModel: string };
    try {
      evalResult = await runProxyEval(userMessageContent);
    } catch (primaryErr) {
      if (!isPictureTask) throw primaryErr;
      // Fallback to text-only evaluation if the active LLM endpoint does not accept multimodal image_url payloads.
      evalResult = await runProxyEval(
        `${userContentText}\n[Lưu ý hệ thống: Model hiện tại không hỗ trợ đọc ảnh trực tiếp; hãy chấm điểm và góp ý dựa trên đề bài văn bản, ngữ pháp, từ vựng và độ trôi chảy.]`,
      );
    }

    const { parsed, usedModel } = evalResult;

    const llmGrammar =
      taskType === 'read_aloud' ? null : roundToTenth(parsed.gra ?? parsed.score_grammar, 1.0, 9.0);
    const llmContext =
      taskType === 'read_aloud'
        ? null
        : roundToTenth(parsed.fc ?? parsed.score_fluency_coherence ?? parsed.score_context, 1.0, 9.0);
    const llmLexical =
      taskType === 'read_aloud'
        ? null
        : roundToTenth(parsed.lr ?? parsed.score_lexical ?? parsed.gra ?? parsed.score_grammar, 1.0, 9.0);

    // Unify with Python backend's calibrated true-IELTS 4-pillar pipeline (1-decimal precision)
    const backendFc =
      pronunciationScores.fc != null && !Number.isNaN(Number(pronunciationScores.fc))
        ? Number(pronunciationScores.fc)
        : flu > 0
          ? flu
          : null;

    const scoreGrammar = llmGrammar;
    const scoreContext =
      taskType === 'read_aloud' || llmContext == null
        ? null
        : !isPictureTask && backendFc != null && backendFc >= 1.0
          ? roundToTenth(0.75 * llmContext + 0.25 * backendFc, 1.0, 9.0)
          : llmContext;
    const scoreLexical = llmLexical;
    const relevanceLevel =
      taskType === 'read_aloud'
        ? 'relevant'
        : String(parsed.relevance_level || ((scoreContext ?? 0) < 3.0 ? 'irrelevant' : 'relevant'));

    let scoreTotal: number;
    if (taskType === 'read_aloud') {
      scoreTotal = rawPronTotal;
    } else {
      const rawWeightedTotal =
        rawPronTotal * 0.25 +
        (scoreContext ?? 0) * 0.25 +
        (scoreLexical ?? 0) * 0.25 +
        (scoreGrammar ?? 0) * 0.25;
      scoreTotal = calibrateTotalScoreWithContext(
        rawWeightedTotal,
        scoreContext,
        scoreGrammar,
        scoreLexical,
        relevanceLevel,
        taskType,
      );
    }

    const communicationTips = Array.isArray(parsed.communication_tips)
      ? parsed.communication_tips
          .map((t) => String(t || '').trim())
          .filter(Boolean)
          .slice(0, 3)
      : [];

    return {
      score_total: scoreTotal,
      score_pronunciation: rawPronTotal,
      score_fluency_coherence: scoreContext,
      score_lexical: scoreLexical,
      score_grammar: scoreGrammar,
      score_context: scoreContext,
      relevance_level: relevanceLevel,
      grammar_errors:
        taskType === 'read_aloud'
          ? []
          : filterSpokenGrammarErrors(parsed.grammar_errors),
      feedback_summary: String(parsed.feedback_summary || 'Đã hoàn thành phân tích câu trả lời.'),
      better_expression: String(parsed.better_expression || ''),
      communication_tips: communicationTips,
      is_fallback: false,
      model_used: usedModel,
    };
  } catch (err) {
    const fb = fallbackHeuristicEval({
      transcript: cleanTranscript,
      pronunciationScores: { ...pronunciationScores, accuracy: acc, fluency: flu, prosodic: pro, total: rawPronTotal },
      taskType,
    });
    fb.is_fallback = true;
    fb.fallback_reason = err instanceof Error ? err.message : String(err);
    return fb;
  }
}

function buildDialogueExaminerSystemPrompt(hasBeIelts4: boolean): string {
  const spokenRule = `QUY TẮC VĂN NÓI BẮT BUỘC: Đây là bản chép lời NÓI (ASR transcript). TUYỆT ĐỐI KHÔNG bắt lỗi và KHÔNG nhận xét về viết hoa/viết thường, dấu câu (dấu chấm, dấu phẩy, dấu chấm hỏi, dấu ba chấm), khoảng trắng, dấu gạch nối đánh vần (S-O-P-H-I-A), hay cách viết số (8 vs eight). KHÔNG quy từ đệm (uh, um, er, erm, hmm), lặp từ/lặp chữ hoặc tự sửa lời (ví dụ "I like like", "tur turco", "D-D-U-C", "K-H-A-A-O-A") thành lỗi ngữ pháp trong grammar_errors — đây là lỗi độ trôi chảy (FC), KHÔNG phải lỗi ngữ pháp (GRA). Trong conversation_summary và communication_tips, hãy nhận xét rõ về ngập ngừng, từ đệm, lặp từ, ngắt nghỉ dài và các lượt giáo viên (T) phải xen vào nhắc/hỏi lại/gợi ý ngắn để học viên hoàn thành câu (nếu có). CHỈ đưa vào grammar_errors những lỗi ngữ pháp văn nói thật sự (thiếu mạo từ/số nhiều/động từ to-be, sai hòa hợp chủ-vị/đại từ, sai từ loại, thiếu chủ ngữ/động từ).`;
  const sharedRules = `CHỈ đánh giá lượt S (KHÔNG bắt lỗi T). turn_index khớp ĐÚNG số đứng trước ".S:" (KHÔNG dùng số nhóm Q#); error_text trích nguyên văn từ S (không lỗi -> []). ${spokenRule}
Trả JSON:`;

  if (hasBeIelts4) {
    return `Giám khảo IELTS Speaking (điểm PR/FC/LR/GRA đã có sẵn, KHÔNG chấm lại). ${sharedRules}
{"conversation_summary":"<2-4 câu VI ngắn gọn, khách quan theo 4 tiêu chí IELTS (FC, LR, GRA, PR), tập trung điểm mạnh và lỗi nói thực tế>","grammar_errors":[{"turn_index":<int>,"error_text":"...","fix":"...","explanation":"<ngắn VI>"}],"communication_tips":["<gợi ý luyện nói VI 1>","<gợi ý luyện nói VI 2>"],"better_dialogue_expressions":["<câu mẫu EN 1>","<câu mẫu EN 2>"]}`;
  }

  return `Giám khảo IELTS Speaking chính thức (1.0-9.0, 1 chữ số thập phân; PR đã có sẵn, chấm FC/LR/GRA cho S; câu trả lời ngắn kiểu A1-A2 đạt 3.0-4.5, B1-B2 đạt 5.0-6.5, C1-C2 đạt 7.0-9.0). ${sharedRules}
{"fc":<1.0-9.0>,"lr":<1.0-9.0>,"gra":<1.0-9.0>,"conversation_summary":"<2-4 câu VI theo 4 tiêu chí IELTS>","grammar_errors":[{"turn_index":<int>,"error_text":"...","fix":"...","explanation":"<ngắn VI>"}],"communication_tips":["<gợi ý luyện nói VI 1>","<gợi ý luyện nói VI 2>"],"better_dialogue_expressions":["<câu mẫu EN 1>","<câu mẫu EN 2>"]}`;
}

function fallbackConversationHeuristic({
  studentTurns,
  studentFullText,
  pronunciationScores,
}: {
  studentTurns: DialogueTurn[];
  studentFullText: string;
  pronunciationScores: Partial<PronunciationScores>;
}): AiEvalResult {
  void studentTurns;
  const rawPron = clampScore(
    pronunciationScores.p ?? pronunciationScores.accuracy ?? pronunciationScores.total ?? 7.0,
    1.0,
    9.0,
  );
  const fc = clampScore(pronunciationScores.fc ?? pronunciationScores.fluency ?? rawPron, 1.0, 9.0);
  const lr = clampScore(pronunciationScores.lr ?? pronunciationScores.lexical ?? rawPron, 1.0, 9.0);
  const gra = clampScore(pronunciationScores.gra ?? pronunciationScores.grammar ?? rawPron, 1.0, 9.0);

  const total =
    pronunciationScores.total != null &&
    pronunciationScores.fc != null &&
    pronunciationScores.lr != null &&
    pronunciationScores.gra != null
      ? clampScore(pronunciationScores.total, 1.0, 9.0)
      : clampScore((rawPron + fc + lr + gra) / 4.0, 1.0, 9.0);
  const summary = 'Học viên tương tác tự nhiên, phát âm rõ ràng và phản xạ tích cực với giáo viên trong toàn bộ buổi học.';

  const fallbackGrammarErrors: AiEvalResult['grammar_errors'] = [];
  const lowerText = studentFullText.toLowerCase();
  if (/\bi is\b/.test(lowerText)) {
    fallbackGrammarErrors.push({
      error_text: 'I is',
      fix: 'I am',
      explanation: "Đại từ 'I' đi với động từ to be ở hiện tại là 'am', không dùng 'is'.",
    });
  }
  if (/\bi are\b/.test(lowerText)) {
    fallbackGrammarErrors.push({
      error_text: 'I are',
      fix: 'I am',
      explanation: "Đại từ 'I' đi với động từ to be ở hiện tại là 'am', không dùng 'are'.",
    });
  }
  if (/\b(he|she|it) don't\b/.test(lowerText)) {
    fallbackGrammarErrors.push({
      error_text: "don't (với He/She/It)",
      fix: "doesn't",
      explanation: "Chủ ngữ ngôi thứ 3 số ít đi với trợ động từ phủ định 'doesn't'.",
    });
  }
  if (/\bmany people is\b/.test(lowerText)) {
    fallbackGrammarErrors.push({
      error_text: 'many people is',
      fix: 'many people are',
      explanation: "'People' là danh từ số nhiều, đi với động từ to be 'are'.",
    });
  }

  return {
    score_total: total,
    score_pronunciation: rawPron,
    score_fluency_coherence: fc,
    score_lexical: lr,
    score_grammar: gra,
    score_context: fc,
    conversation_summary: summary,
    grammar_errors: fallbackGrammarErrors,
    communication_tips: [
      'Nên mở rộng câu trả lời bằng cách thêm lý do (Because...) hoặc nêu thêm ví dụ cụ thể.',
      'Tiếp tục duy trì phản xạ giao tiếp tự tin và phát huy ngữ điệu tự nhiên.',
    ],
    better_dialogue_expressions: [],
    is_fallback: true,
  };
}

export async function evaluateConversationWithAi({
  dialogueTurns = [],
  qaGroups = [],
  pronunciationScores = {},
  gpuUrlFallback = '',
}: {
  dialogueTurns?: DialogueTurn[];
  qaGroups?: DialogueQaGroup[];
  pronunciationScores?: Partial<PronunciationScores>;
  gpuUrlFallback?: string;
}): Promise<AiEvalResult> {
  const runtime = await syncLlmConfigFromSupabase();
  const hasBeIelts4 =
    pronunciationScores.p != null &&
    pronunciationScores.fc != null &&
    pronunciationScores.lr != null &&
    pronunciationScores.gra != null;
  const rawPronTotal = clampScore(
    pronunciationScores.p ?? pronunciationScores.accuracy ?? pronunciationScores.total ?? 0,
    1.0,
    9.0,
  );
  const beFc = pronunciationScores.fc != null ? clampScore(pronunciationScores.fc, 1.0, 9.0) : null;
  const beLr = pronunciationScores.lr != null ? clampScore(pronunciationScores.lr, 1.0, 9.0) : null;
  const beGra = pronunciationScores.gra != null ? clampScore(pronunciationScores.gra, 1.0, 9.0) : null;
  const beTotal = pronunciationScores.total != null ? clampScore(pronunciationScores.total, 1.0, 9.0) : null;

  const studentTurns = dialogueTurns.filter((t) => t.role === 'student' || t.speaker === 'Student');
  const studentFullText = studentTurns.map((t) => t.transcript || '').join(' ').trim();

  if (!studentFullText) {
    return {
      score_total: 1.0,
      score_pronunciation: 1.0,
      score_fluency_coherence: 1.0,
      score_lexical: 1.0,
      score_grammar: 1.0,
      score_context: 1.0,
      conversation_summary: 'Không phát hiện thấy lượt nói nào của học viên trong đoạn hội thoại.',
      grammar_errors: [],
      communication_tips: ['Cần tích cực tương tác và phản hồi giáo viên trong suốt cuộc hội thoại.'],
      better_dialogue_expressions: [],
      is_fallback: false,
    };
  }

  const formatTurnLine = (t: DialogueTurn, idx: number): string => {
    const tag = t.role === 'teacher' || t.speaker === 'Teacher' ? 'T' : 'S';
    const baseText =
      tag === 'S' && t.pause_annotated && t.pause_annotated.includes('[pause')
        ? t.pause_annotated.trim()
        : (t.transcript || '').trim();
    const extra: string[] = [];
    if (tag === 'S' && (t.pause_count || 0) > 0) {
      extra.push(`pause:${t.pause_count}x/${(t.max_pause_sec || 0).toFixed(1)}s`);
    }
    if (tag === 'S' && (t.speech_wpm || 0) > 0) {
      extra.push(`wpm:${Math.round(t.speech_wpm || 0)}`);
    }
    return `${idx + 1}.${tag}: ${baseText}${extra.length ? ` (${extra.join(', ')})` : ''}`;
  };

  let conversationTranscript: string;
  if (Array.isArray(qaGroups) && qaGroups.length > 0) {
    const covered = new Set<number>();
    const blocks: string[] = [];
    for (const grp of qaGroups) {
      const validIds = (grp.turn_ids || []).filter(
        (id) => Number.isInteger(id) && id >= 1 && id <= dialogueTurns.length,
      );
      if (validIds.length === 0) continue;
      validIds.forEach((id) => covered.add(id));
      const tags: string[] = [];
      if (grp.has_nudge) tags.push('GV nhắc');
      if (grp.has_hesitation) tags.push('Ngập ngừng');
      if (grp.scored === false) tags.push('Không chấm');
      const header = `[Trao đổi${tags.length ? ` | ${tags.join(', ')}` : ''}]`;
      const lines = validIds.map((id) => formatTurnLine(dialogueTurns[id - 1], id - 1));
      blocks.push([header, ...lines].join('\n'));
    }
    const leftovers = dialogueTurns
      .map((t, idx) => ({ t, idx }))
      .filter(({ idx }) => !covered.has(idx + 1))
      .map(({ t, idx }) => formatTurnLine(t, idx));
    if (leftovers.length > 0) {
      blocks.push(['[Khác]', ...leftovers].join('\n'));
    }
    conversationTranscript = blocks.join('\n\n');
  } else {
    conversationTranscript = dialogueTurns.map((t, idx) => formatTurnLine(t, idx)).join('\n');
  }

  const scoreContextLine = hasBeIelts4
    ? `Scores(1-9): PR=${rawPronTotal.toFixed(1)}, FC=${beFc!.toFixed(1)}, LR=${beLr!.toFixed(1)}, GRA=${beGra!.toFixed(1)}, OV=${(beTotal ?? (rawPronTotal + beFc! + beLr! + beGra!) / 4).toFixed(1)}`
    : `PR=${rawPronTotal.toFixed(1)}/9.0`;

  const userPrompt = `${conversationTranscript}\n${scoreContextLine}`;

  try {
    const data = await callAiProxy({
      action: 'eval_conversation',
      messages: [
        { role: 'system', content: buildDialogueExaminerSystemPrompt(hasBeIelts4) },
        { role: 'user', content: userPrompt },
      ],
      temperature: 0.0,
      gpuUrlFallback,
    });

    const rawContent = data.content || '';
    const usedModel = data.model || runtime.llmModel;

    let parsed: Record<string, unknown> | null = null;
    try {
      const cleanJson = rawContent.replace(/```json/gi, '').replace(/```/g, '').trim();
      parsed = JSON.parse(cleanJson) as Record<string, unknown>;
    } catch {
      const match = rawContent.match(/\{[\s\S]*\}/);
      if (match) {
        parsed = JSON.parse(match[0]) as Record<string, unknown>;
      } else {
        throw new Error('Phản hồi từ AI không có cấu trúc JSON hợp lệ.');
      }
    }

    const studentGrammarErrors = filterSpokenGrammarErrors(parsed.grammar_errors, dialogueTurns);

    // Preserve calibrated per-turn IELTS 4-pillar averages from Backend when available
    const finalPr = rawPronTotal;
    const finalFc = hasBeIelts4
      ? beFc!
      : roundToTenth(parsed.fc ?? parsed.score_fluency_coherence ?? parsed.score_context, 1.0, 9.0);
    const finalLr = hasBeIelts4
      ? beLr!
      : roundToTenth(parsed.lr ?? parsed.score_lexical ?? parsed.gra ?? parsed.score_grammar, 1.0, 9.0);
    const finalGra = hasBeIelts4
      ? beGra!
      : roundToTenth(parsed.gra ?? parsed.score_grammar, 1.0, 9.0);
    const finalTotal = hasBeIelts4
      ? (beTotal ?? clampScore((finalPr + finalFc + finalLr + finalGra) / 4.0, 1.0, 9.0))
      : clampScore((finalPr + finalFc + finalLr + finalGra) / 4.0, 1.0, 9.0);

    return {
      score_total: finalTotal,
      score_pronunciation: finalPr,
      score_fluency_coherence: finalFc,
      score_lexical: finalLr,
      score_grammar: finalGra,
      score_context: finalFc,
      conversation_summary: String(parsed.conversation_summary || 'Đã hoàn thành đánh giá hội thoại.'),
      grammar_errors: studentGrammarErrors,
      communication_tips: Array.isArray(parsed.communication_tips)
        ? (parsed.communication_tips as string[])
        : [],
      better_dialogue_expressions: Array.isArray(parsed.better_dialogue_expressions)
        ? (parsed.better_dialogue_expressions as string[])
        : [],
      is_fallback: false,
      model_used: usedModel,
    };
  } catch (err) {
    const fb = fallbackConversationHeuristic({
      studentTurns,
      studentFullText,
      pronunciationScores,
    });
    fb.is_fallback = true;
    fb.fallback_reason = err instanceof Error ? err.message : String(err);
    return fb;
  }
}


