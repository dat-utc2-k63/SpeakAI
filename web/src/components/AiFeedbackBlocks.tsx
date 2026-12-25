'use client';

import React from 'react';
import {
  AlertCircle,
  AlertTriangle,
  ArrowRight,
  Award,
  CheckCircle2,
  Cpu,
  GraduationCap,
  Lightbulb,
  MessageSquareQuote,
  Presentation,
  Volume2,
  Waves,
} from 'lucide-react';
import { formatScoreValue, getIeltsBandLabel } from '@/lib/utils';
import type {
  AiEvalResult,
  AssessmentResultJson,
  DialogueQaGroup,
  DialogueTurn,
  WordDetailItem,
} from '@/lib/types';

function SafeSummaryLines({ text }: { text: string }) {
  const lines = String(text || '').split('\n');
  return (
    <div className="space-y-1.5 text-sm leading-relaxed text-slate-700">
      {lines.map((raw, idx) => {
        const trimmed = raw.trim();
        if (!trimmed) return null;
        if (trimmed.startsWith('## ')) {
          return (
            <h6 key={idx} className="pt-1 font-bold text-slate-900">
              {trimmed.slice(3)}
            </h6>
          );
        }
        return <p key={idx}>{trimmed.replace(/\*\*/g, '')}</p>;
      })}
    </div>
  );
}

interface ComprehensiveAiFeedbackProps {
  aiEval?: AiEvalResult | null;
  otf?: { summary?: string; tips?: string[] } | null;
  scores: {
    total?: number | null;
    accuracy?: number | null;
    context?: number | null;
    lexical?: number | null;
    grammar?: number | null;
  };
}

export function ComprehensiveAiFeedback({ aiEval, otf, scores }: ComprehensiveAiFeedbackProps) {
  const isFallback = Boolean(aiEval?.is_fallback);
  const hasAi = Boolean(aiEval);
  const otfTips = Array.isArray(otf?.tips) ? otf.tips : [];
  const otfSummary = otf?.summary || '';

  const totalNum = Number(aiEval?.score_total ?? scores.total ?? 0);
  const prScore = formatScoreValue(aiEval?.score_pronunciation ?? scores.accuracy ?? scores.total ?? 0);
  const fcScore = formatScoreValue(
    aiEval?.score_fluency_coherence ?? aiEval?.score_context ?? scores.context ?? null,
  );
  const lrScore = formatScoreValue(aiEval?.score_lexical ?? scores.lexical ?? null);
  const graScore = formatScoreValue(aiEval?.score_grammar ?? scores.grammar ?? null);

  const bandInfo = getIeltsBandLabel(totalNum);
  const grammarErrors = aiEval?.grammar_errors || [];
  const expressions = aiEval?.better_dialogue_expressions || [];
  const commTips = aiEval?.communication_tips || [];

  return (
    <div className="space-y-4">
      <div className="rounded-2xl border border-slate-200 bg-slate-50/75 p-4">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2 border-b border-slate-200/80 pb-2.5">
          <div className="flex flex-wrap items-center gap-2">
            <Award className="h-5 w-5 text-amber-500" />
            <span className="font-bold text-slate-900">Nhận Xét Cuộc Hội Thoại</span>
            <span className={`rounded-full border px-2.5 py-0.5 text-xs font-semibold ${bandInfo.badgeClass}`}>
              {bandInfo.band} · {bandInfo.level}
            </span>
          </div>
          {hasAi && !isFallback ? (
            <span className="inline-flex items-center gap-1 rounded-md border border-blue-200 bg-blue-50 px-2.5 py-0.5 text-xs font-medium text-blue-700">
              <CheckCircle2 className="size-3.5" />
              Nhận xét chi tiết
            </span>
          ) : (
            <span className="inline-flex items-center gap-1 rounded-md border border-slate-200 bg-white px-2.5 py-0.5 text-xs font-medium text-slate-600">
              <Cpu className="size-3.5" />
              Đánh giá tự động
            </span>
          )}
        </div>
        <SafeSummaryLines
          text={
            aiEval?.conversation_summary ||
            otfSummary ||
            'Đã hoàn thành phân tích toàn diện cuộc hội thoại.'
          }
        />
      </div>

      <div>
        <div className="mb-2 text-xs font-semibold uppercase text-slate-500">
          Chi tiết 4 tiêu chí IELTS Speaking (Band 1.0 – 9.0)
        </div>
        <div className="grid grid-cols-2 gap-2.5 md:grid-cols-4">
          <div className="rounded-lg border border-slate-200 bg-white p-3 text-center">
            <div className="text-xl font-bold text-emerald-700 tabular-nums">{prScore}</div>
            <div className="mt-1 text-xs font-semibold text-slate-900">Pronunciation (P)</div>
            <div className="text-[11px] text-slate-500">Phát âm &amp; Ngữ điệu</div>
          </div>

          <div className="rounded-lg border border-slate-200 bg-white p-3 text-center">
            <div className="text-xl font-bold text-blue-600 tabular-nums">{fcScore}</div>
            <div className="mt-1 text-xs font-semibold text-slate-900">Fluency &amp; Coherence (FC)</div>
            <div className="text-[11px] text-slate-500">Độ trôi chảy &amp; Mạch lạc</div>
          </div>

          <div className="rounded-lg border border-slate-200 bg-white p-3 text-center">
            <div className="text-xl font-bold text-amber-700 tabular-nums">{lrScore}</div>
            <div className="mt-1 text-xs font-semibold text-slate-900">Lexical Resource (LR)</div>
            <div className="text-[11px] text-slate-500">Từ vựng &amp; Diễn đạt</div>
          </div>

          <div className="rounded-lg border border-slate-200 bg-white p-3 text-center">
            <div className="text-xl font-bold text-slate-800 tabular-nums">{graScore}</div>
            <div className="mt-1 text-xs font-semibold text-slate-900">Grammatical Range (GRA)</div>
            <div className="text-[11px] text-slate-500">Ngữ pháp &amp; Cấu trúc</div>
          </div>
        </div>
      </div>

      {grammarErrors.length > 0 ? (
        <div className="space-y-2">
          <div className="flex items-center gap-1.5 text-xs font-bold text-amber-700">
            <AlertTriangle className="h-4 w-4" />
            <span>Các điểm ngữ pháp &amp; cấu trúc cần sửa ({grammarErrors.length}):</span>
          </div>
          <div className="space-y-2">
            {grammarErrors.map((ge, idx) => (
              <div
                key={idx}
                className="rounded-2xl border border-slate-200 bg-white p-3.5 text-xs space-y-1.5 shadow-sm"
              >
                <div className="flex flex-wrap items-center gap-2">
                  <span className="rounded-md border border-rose-200 bg-rose-50 px-2 py-0.5 font-semibold text-rose-700">
                    {ge.turn_index ? `Lượt ${ge.turn_index}` : `Lỗi ${idx + 1}`}
                  </span>
                  <span className="font-mono text-rose-600 line-through">
                    &ldquo;{ge.error_text}&rdquo;
                  </span>
                  <ArrowRight className="h-3.5 w-3.5 text-slate-400" />
                  <span className="rounded-md border border-emerald-200 bg-emerald-50 px-2 py-0.5 font-semibold text-emerald-700">
                    Sửa chuẩn
                  </span>
                  <span className="font-mono font-bold text-emerald-700">
                    &ldquo;{ge.fix}&rdquo;
                  </span>
                </div>
                {ge.explanation && (
                  <div className="border-l-2 border-amber-400 pl-2.5 text-slate-600">
                    {ge.explanation}
                  </div>
                )}
              </div>
            ))}
          </div>
        </div>
      ) : hasAi ? (
        <div className="flex items-center gap-2 rounded-2xl border border-emerald-200 bg-emerald-50 px-3.5 py-2.5 text-xs text-emerald-800">
          <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-600" />
          <span>
            <strong>Ngữ pháp đạt chuẩn:</strong> Học viên kiểm soát cấu trúc ngữ pháp tốt trong các lượt nói.
          </span>
        </div>
      ) : null}

      {otfTips.length > 0 && (
        <div className="clean-feedback-box">
          <div className="mb-1.5 flex items-center gap-1.5 text-xs font-semibold uppercase text-amber-800">
            <Waves className="size-4" />
            Gợi ý cải thiện phát âm
          </div>
          <ul className="space-y-1 text-xs text-slate-700">
            {otfTips.map((tip, idx) => (
              <li key={idx} className="flex items-start gap-2">
                <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-amber-500" />
                <span>{tip}</span>
              </li>
            ))}
          </ul>
        </div>
      )}

      {expressions.length > 0 && (
        <div className="rounded-2xl border border-emerald-200 bg-emerald-50/60 p-3.5">
          <div className="mb-2 flex items-center gap-1.5 text-xs font-bold text-emerald-800">
            <MessageSquareQuote className="h-4 w-4" />
            Cách diễn đạt mẫu tự nhiên hơn
          </div>
          <div className="space-y-1.5">
            {expressions.map((exp, idx) => (
              <div
                key={idx}
                className="border-l-2 border-emerald-500 pl-3 text-xs italic text-slate-700"
              >
                &ldquo;{exp}&rdquo;
              </div>
            ))}
          </div>
        </div>
      )}

      {commTips.length > 0 && (
        <div className="rounded-2xl border border-sky-200 bg-sky-50/65 p-3.5">
          <div className="mb-1.5 flex items-center gap-1.5 text-xs font-bold text-sky-800">
            <Lightbulb className="h-4 w-4" />
            Lời khuyên giao tiếp &amp; phản xạ tự nhiên
          </div>
          <ul className="list-disc space-y-1 pl-5 text-xs text-slate-700">
            {commTips.map((tip, idx) => (
              <li key={idx}>{tip}</li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}

interface PronunciationFeedbackItem {
  key: string;
  contrast: string;
  word?: string;
  ruleName?: string;
  tipText?: string;
}

function extractPronunciationFeedback(turns: DialogueTurn[]): {
  words: WordDetailItem[];
  wordsStatusMap: Map<string, 'warning' | 'bad'>;
  feedbackItems: PronunciationFeedbackItem[];
  hasScoredTurn: boolean;
} {
  const words: WordDetailItem[] = [];
  const wordsStatusMap = new Map<string, 'warning' | 'bad'>();
  const feedbackItems: PronunciationFeedbackItem[] = [];
  const seen = new Set<string>();
  let hasScoredTurn = false;

  for (const t of turns) {
    if (!t) continue;
    if (t.scored) hasScoredTurn = true;
    if (Array.isArray(t.words_detail) && t.words_detail.length > 0) {
      words.push(...t.words_detail);
    }
    const phs = t.errors?.phonemes || [];
    for (const p of phs) {
      if (!(p.is_suspicious || (p.error_probability !== undefined && p.error_probability >= 0.5))) {
        continue;
      }
      const targetIpa = p.target_ipa || (p.phoneme ? `/${p.phoneme}/` : '');
      const actualIpa = p.actual_ipa || '';
      const contrast =
        actualIpa && actualIpa !== targetIpa ? `${targetIpa} → ${actualIpa}` : targetIpa;
      const ruleName = p.rule_name_vi ? p.rule_name_vi.split('(')[0].trim() : '';
      const tipText = p.articulatory_tip || p.tip || '';
      const dedupKey = `${contrast}_${p.word || ''}`;
      if (seen.has(dedupKey)) continue;
      seen.add(dedupKey);

      if (p.word) {
        const wKey = p.word.toLowerCase().replace(/[^a-z0-9]/g, '');
        const sev: 'warning' | 'bad' =
          p.severity === 'critical' || p.severity === 'bad' ? 'bad' : 'warning';
        if (!wordsStatusMap.has(wKey) || sev === 'bad') {
          wordsStatusMap.set(wKey, sev);
        }
      }

      feedbackItems.push({ key: dedupKey, contrast, word: p.word, ruleName, tipText });
    }
  }

  return { words, wordsStatusMap, feedbackItems, hasScoredTurn };
}

export function WordPronunciationHighlight({
  resultJson,
  fallbackTranscript = '',
  showCleanBadge = false,
}: {
  resultJson?: {
    dialogue?: { turns?: DialogueTurn[] };
    turns?: DialogueTurn[];
    student?: { no_valid_speech?: boolean };
  } | null;
  fallbackTranscript?: string;
  showCleanBadge?: boolean;
}) {
  const turns = (resultJson?.dialogue?.turns || resultJson?.turns || []).filter(
    (t) => t && t.role !== 'teacher',
  );
  const { words, wordsStatusMap, feedbackItems, hasScoredTurn } =
    extractPronunciationFeedback(turns);

  if (words.length === 0 && !fallbackTranscript.trim()) return null;

  const displayWords: WordDetailItem[] =
    words.length > 0
      ? words
      : fallbackTranscript
          .split(/\s+/)
          .filter(Boolean)
          .map((w) => ({ word: w, status: 'good' }));

  return (
    <div className="space-y-2">
      <div className="word-token-stream !my-0">
        {displayWords.map((wd, idx) => {
          const wKey = (wd.word || '').toLowerCase().replace(/[^a-z0-9]/g, '');
          const fbStatus = wordsStatusMap.get(wKey);
          const status = fbStatus || wd.status || 'good';
          const titleText = `${wd.word}${wd.word_ipa ? ` · ${wd.word_ipa}` : ''}${
            status === 'good' ? ' (Phát âm đạt chuẩn)' : ' (Có âm vị cần lưu ý)'
          }`;
          return (
            <div key={idx} className={`word-token ${status}`} title={titleText}>
              <span className="word-text">{wd.word}</span>
              {wd.word_ipa && <span className="word-ipa">{wd.word_ipa}</span>}
            </div>
          );
        })}
      </div>

      {feedbackItems.length > 0 ? (
        <div className="clean-feedback-box mt-2.5">
          <div className="mb-1.5 flex items-center gap-1.5 text-[11px] font-semibold uppercase text-amber-800">
            <Waves className="size-3.5" />
            Gợi ý sửa phát âm ({feedbackItems.length})
          </div>
          <div className="space-y-1.5 text-xs text-slate-700">
            {feedbackItems.map((fi, fIdx) => (
              <div key={fIdx} className="flex flex-wrap items-center gap-1.5">
                <AlertCircle className="h-3.5 w-3.5 shrink-0 text-amber-600" />
                <span className="font-bold text-slate-900">{fi.contrast}</span>
                {fi.word && (
                  <span>
                    trong <strong>&ldquo;{fi.word}&rdquo;</strong>
                  </span>
                )}
                {fi.ruleName && <span className="rule-tag">{fi.ruleName}</span>}
                {fi.tipText && <span className="italic text-slate-600">— {fi.tipText}</span>}
              </div>
            ))}
          </div>
        </div>
      ) : (
        showCleanBadge &&
        hasScoredTurn &&
        !resultJson?.student?.no_valid_speech && (
          <div className="flex items-center gap-1.5 rounded-lg border border-emerald-200 bg-emerald-50/75 px-2.5 py-1.5 text-xs text-emerald-800">
            <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-emerald-600" />
            <span>Phát âm rõ ràng, chưa phát hiện lỗi âm vị đáng lưu ý.</span>
          </div>
        )
      )}
    </div>
  );
}

export interface PracticeAnswerFeedbackBlockProps {
  resultJson?: AssessmentResultJson | null;
  fallbackTranscript?: string;
  taskType?: string | null;
  scoreGrammar?: number | null;
  scoreContext?: number | null;
  scoreLexical?: number | null;
  showTranscriptLabel?: boolean;
}

export function PracticeAnswerFeedbackBlock({
  resultJson,
  fallbackTranscript = '',
  taskType,
  scoreGrammar,
  scoreContext,
  scoreLexical,
  showTranscriptLabel = false,
}: PracticeAnswerFeedbackBlockProps) {
  const aiEval = resultJson?.llm_eval || resultJson?.ai_eval || null;
  const noValidSpeech = Boolean(resultJson?.student?.no_valid_speech);
  const isReadAloud =
    taskType === 'read_aloud' ||
    (taskType == null &&
      scoreGrammar == null &&
      scoreContext == null &&
      scoreLexical == null &&
      aiEval?.score_grammar == null &&
      aiEval?.score_context == null &&
      aiEval?.score_lexical == null);
  const isFallback = Boolean(aiEval?.is_fallback);
  const grammarErrors = aiEval?.grammar_errors || [];
  const commTips = Array.isArray(aiEval?.communication_tips)
    ? aiEval.communication_tips.map((t) => String(t || '').trim()).filter(Boolean)
    : [];
  const otfTips = Array.isArray(resultJson?.overall_transformer_feedback?.tips)
    ? resultJson.overall_transformer_feedback.tips.map((t) => String(t || '').trim()).filter(Boolean)
    : [];

  const studentTurns = (resultJson?.dialogue?.turns || resultJson?.turns || []).filter(
    (t) => t && t.role !== 'teacher',
  );
  const hasTranscriptSection = Boolean(fallbackTranscript.trim() || studentTurns.length > 0);
  const hasPhonemeTips = extractPronunciationFeedback(studentTurns).feedbackItems.length > 0;
  const summaryText =
    aiEval?.feedback_summary ||
    (noValidSpeech && resultJson?.student?.message ? resultJson.student.message : '');

  return (
    <div className="space-y-3">
      {hasTranscriptSection && (
        <div className="rounded-xl border border-slate-200 bg-slate-50/75 p-3">
          {showTranscriptLabel && (
            <div className="mb-2 flex items-center gap-1.5 text-xs font-semibold text-slate-600">
              <MessageSquareQuote className="h-3.5 w-3.5 text-blue-600" />
              Nội dung bạn đã nói (kèm phiên âm IPA &amp; lỗi phát âm):
            </div>
          )}
          <WordPronunciationHighlight
            resultJson={resultJson}
            fallbackTranscript={fallbackTranscript}
            showCleanBadge
          />
        </div>
      )}

      {summaryText && (
        <div className="rounded-xl border border-amber-200 bg-amber-50/70 p-3.5 space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="flex items-center gap-1.5 text-xs font-bold text-amber-900">
              <Award className="h-4 w-4 text-amber-600" />
              Nhận xét AI
            </span>
            {aiEval && !isFallback && !noValidSpeech ? (
              <span className="inline-flex items-center gap-1 rounded-md border border-blue-200 bg-blue-50 px-2 py-0.5 text-[11px] font-medium text-blue-700">
                <CheckCircle2 className="size-3" />
                Nhận xét chi tiết
              </span>
            ) : isFallback ? (
              <span className="inline-flex items-center gap-1 rounded-md border border-amber-300 bg-white px-2 py-0.5 text-[11px] font-medium text-amber-800">
                <Cpu className="size-3" />
                Đánh giá tự động (dự phòng)
              </span>
            ) : null}
          </div>
          <SafeSummaryLines text={summaryText} />
          {isFallback && aiEval?.fallback_reason && (
            <p className="text-[11px] text-amber-800/80">
              Không kết nối được máy chủ nhận xét AI chi tiết ({aiEval.fallback_reason}).
            </p>
          )}
        </div>
      )}

      {grammarErrors.length > 0 ? (
        <div className="space-y-2">
          <div className="flex items-center gap-1.5 text-xs font-bold text-amber-700">
            <AlertTriangle className="h-4 w-4" />
            <span>Các điểm ngữ pháp &amp; cấu trúc cần sửa ({grammarErrors.length}):</span>
          </div>
          <div className="space-y-2">
            {grammarErrors.map((ge, idx) => (
              <div
                key={idx}
                className="rounded-xl border border-slate-200 bg-white p-3 text-xs space-y-1.5 shadow-sm"
              >
                <div className="flex flex-wrap items-center gap-2">
                  <span className="rounded-md border border-rose-200 bg-rose-50 px-2 py-0.5 font-semibold text-rose-700">
                    Lỗi {idx + 1}
                  </span>
                  <span className="font-mono text-rose-600 line-through">
                    &ldquo;{ge.error_text}&rdquo;
                  </span>
                  <ArrowRight className="h-3.5 w-3.5 text-slate-400" />
                  <span className="rounded-md border border-emerald-200 bg-emerald-50 px-2 py-0.5 font-semibold text-emerald-700">
                    Sửa chuẩn
                  </span>
                  <span className="font-mono font-bold text-emerald-700">
                    &ldquo;{ge.fix}&rdquo;
                  </span>
                </div>
                {ge.explanation && (
                  <div className="border-l-2 border-amber-400 pl-2.5 text-slate-600">
                    {ge.explanation}
                  </div>
                )}
              </div>
            ))}
          </div>
        </div>
      ) : !isReadAloud && aiEval && !isFallback && !noValidSpeech ? (
        <div className="flex items-center gap-2 rounded-xl border border-emerald-200 bg-emerald-50 px-3 py-2 text-xs text-emerald-800">
          <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-600" />
          <span>
            <strong>Ngữ pháp đạt chuẩn:</strong> Câu trả lời kiểm soát cấu trúc ngữ pháp tốt.
          </span>
        </div>
      ) : null}

      {aiEval?.better_expression && (
        <div className="rounded-xl border border-emerald-200 bg-emerald-50/60 p-3">
          <div className="mb-1.5 flex items-center gap-1.5 text-xs font-bold text-emerald-800">
            <MessageSquareQuote className="h-4 w-4" />
            Gợi ý diễn đạt tự nhiên hơn
          </div>
          <div className="border-l-2 border-emerald-500 pl-3 text-xs italic text-slate-700">
            &ldquo;{aiEval.better_expression}&rdquo;
          </div>
        </div>
      )}

      {commTips.length > 0 && (
        <div className="rounded-xl border border-sky-200 bg-sky-50/65 p-3">
          <div className="mb-1.5 flex items-center gap-1.5 text-xs font-bold text-sky-800">
            <Lightbulb className="h-4 w-4" />
            Lời khuyên cải thiện &amp; phản xạ
          </div>
          <ul className="list-disc space-y-1 pl-5 text-xs text-slate-700">
            {commTips.map((tip, idx) => (
              <li key={idx}>{tip}</li>
            ))}
          </ul>
        </div>
      )}

      {otfTips.length > 0 && !hasPhonemeTips && (
        <div className="clean-feedback-box">
          <div className="mb-1.5 flex items-center gap-1.5 text-xs font-semibold uppercase text-amber-800">
            <Waves className="size-4" />
            Gợi ý cải thiện phát âm
          </div>
          <ul className="space-y-1 text-xs text-slate-700">
            {otfTips.map((tip, idx) => (
              <li key={idx} className="flex items-start gap-2">
                <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-amber-500" />
                <span>{tip}</span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}

export function PracticeSessionPronunciationSummary({
  items,
}: {
  items: Array<{ label: string; resultJson?: AssessmentResultJson | null }>;
}) {
  const agg = new Map<
    string,
    { item: PronunciationFeedbackItem; count: number; labels: string[] }
  >();
  let fallbackCount = 0;

  for (const entry of items) {
    const aiEval = entry.resultJson?.llm_eval || entry.resultJson?.ai_eval;
    if (aiEval?.is_fallback) fallbackCount += 1;

    const studentTurns = (entry.resultJson?.dialogue?.turns || entry.resultJson?.turns || []).filter(
      (t) => t && t.role !== 'teacher',
    );
    const { feedbackItems } = extractPronunciationFeedback(studentTurns);
    const seenInEntry = new Set<string>();
    for (const fi of feedbackItems) {
      const existing = agg.get(fi.key);
      if (existing) {
        if (!seenInEntry.has(fi.key)) {
          existing.count += 1;
          existing.labels.push(entry.label);
        }
        if (!existing.item.tipText && fi.tipText) existing.item.tipText = fi.tipText;
        if (!existing.item.ruleName && fi.ruleName) existing.item.ruleName = fi.ruleName;
      } else {
        agg.set(fi.key, {
          item: { ...fi },
          count: 1,
          labels: [entry.label],
        });
      }
      seenInEntry.add(fi.key);
    }
  }

  const topPhonemeErrors = Array.from(agg.values())
    .sort((a, b) => b.count - a.count)
    .slice(0, 8);

  if (topPhonemeErrors.length === 0 && fallbackCount === 0) return null;

  return (
    <div className="section-card space-y-3">
      {topPhonemeErrors.length > 0 && (
        <div className="clean-feedback-box space-y-2">
          <div className="flex items-center gap-1.5 text-xs font-semibold uppercase text-amber-800">
            <Waves className="size-4" />
            Tổng hợp điểm phát âm cần ưu tiên luyện tập ({topPhonemeErrors.length})
          </div>
          <div className="space-y-1.5 text-xs text-slate-700">
            {topPhonemeErrors.map(({ item, labels }) => (
              <div key={item.key} className="flex flex-wrap items-center gap-1.5">
                <AlertCircle className="h-3.5 w-3.5 shrink-0 text-amber-600" />
                <span className="font-bold text-slate-900">{item.contrast}</span>
                {item.word && (
                  <span>
                    trong <strong>&ldquo;{item.word}&rdquo;</strong>
                  </span>
                )}
                {item.ruleName && <span className="rule-tag">{item.ruleName}</span>}
                {item.tipText && <span className="italic text-slate-600">— {item.tipText}</span>}
                <span className="rounded-md border border-amber-300 bg-white px-1.5 py-0.5 text-[10px] font-semibold text-amber-800">
                  {labels.join(', ')}
                </span>
              </div>
            ))}
          </div>
        </div>
      )}

      {fallbackCount > 0 && (
        <div className="flex items-center gap-2 rounded-xl border border-amber-200 bg-amber-50/80 px-3 py-2 text-xs text-amber-900">
          <Cpu className="h-4 w-4 shrink-0 text-amber-700" />
          <span>
            Có <strong>{fallbackCount}</strong> câu đang dùng nhận xét tự động dự phòng do kết nối AI
            tạm gián đoạn.
          </span>
        </div>
      )}
    </div>
  );
}

function renderTurnBubble(
  turn: DialogueTurn,
  idx: number,
  opts?: { compact?: boolean; isNudge?: boolean; hideScoreChips?: boolean },
) {
  const isTeacher = turn.role === 'teacher';
  const sc = turn.scores;
  const hasScores = Boolean(
    !opts?.hideScoreChips &&
      turn.scored &&
      sc &&
      (sc.total !== undefined || sc.score_total !== undefined || sc.overall !== undefined),
  );
  const totalVal = sc?.overall ?? sc?.score_total ?? sc?.total ?? 0;
  const pVal = sc?.p ?? sc?.score_pronunciation ?? sc?.accuracy;
  const fcVal = sc?.fc ?? sc?.score_fluency_coherence ?? sc?.context;
  const lrVal = sc?.lr ?? sc?.score_lexical ?? sc?.lexical;
  const graVal = sc?.gra ?? sc?.score_grammar ?? sc?.grammar;
  const { words: rawWords, wordsStatusMap: wordsWithFeedback, feedbackItems } =
    extractPronunciationFeedback([turn]);

  const words: WordDetailItem[] =
    rawWords.length > 0
      ? rawWords
      : (turn.transcript || '')
          .split(/\s+/)
          .filter(Boolean)
          .map((w) => ({ word: w, status: 'good' }));

  const compact = Boolean(opts?.compact);

  return (
    <div key={idx} className="flex items-start gap-2.5 sm:gap-3">
      {isTeacher && !compact && (
        <div className="hidden sm:flex h-10 w-10 shrink-0 items-center justify-center rounded-full border-2 border-blue-200 bg-blue-50 text-blue-600">
          <Presentation className="h-4 w-4" />
        </div>
      )}

      <div
        className={`speech-bubble-enhanced flex-1 min-w-0 ${
          isTeacher ? 'teacher-bubble-enhanced' : 'student-bubble-enhanced'
        } ${opts?.isNudge ? 'border-amber-200 bg-amber-50/70' : ''}`}
      >
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 text-xs font-bold text-slate-700">
            {isTeacher ? (
              <>
                <Presentation className={`h-3.5 w-3.5 ${opts?.isNudge ? 'text-amber-600' : 'text-blue-600'}`} />
                <span>{opts?.isNudge ? 'GV gợi ý / nhắc' : 'Giáo viên'}</span>
              </>
            ) : (
              <>
                <GraduationCap className="h-3.5 w-3.5 text-sky-600" />
                <span>Học viên</span>
              </>
            )}
          </div>

          {hasScores && sc ? (
            <div className="flex flex-wrap items-center gap-1.5 text-[11px] tabular-nums">
              <span
                className="rounded-md bg-slate-900 px-2.5 py-0.5 font-semibold text-white"
                title="Điểm IELTS tổng của câu (Overall)"
              >
                Tổng: {Number(totalVal).toFixed(1)}
              </span>
              <span
                className="rounded-md border border-emerald-200 bg-emerald-50 px-2 py-0.5 font-semibold text-emerald-700"
                title="Phát âm (Pronunciation - P)"
              >
                P: {Number(pVal ?? totalVal).toFixed(1)}
              </span>
              <span
                className="rounded-md border border-blue-200 bg-blue-50 px-2 py-0.5 font-semibold text-blue-700"
                title="Lưu loát & Mạch lạc (Fluency & Coherence - FC)"
              >
                FC: {Number(fcVal ?? totalVal).toFixed(1)}
              </span>
              {lrVal != null && (
                <span
                  className="rounded-md border border-amber-200 bg-amber-50 px-2 py-0.5 font-semibold text-amber-700"
                  title="Vốn từ vựng (Lexical Resource - LR)"
                >
                  LR: {Number(lrVal).toFixed(1)}
                </span>
              )}
              {graVal != null && (
                <span
                  className="rounded-md border border-slate-200 bg-slate-100 px-2 py-0.5 font-semibold text-slate-700"
                  title="Ngữ pháp & Cấu trúc (Grammar - GRA)"
                >
                  GRA: {Number(graVal).toFixed(1)}
                </span>
              )}
            </div>
          ) : opts?.hideScoreChips && turn.scored && pVal != null ? (
            <span className="rounded-md border border-emerald-200 bg-emerald-50 px-2 py-0.5 text-[11px] font-semibold tabular-nums text-emerald-700">
              P lượt này: {Number(pVal).toFixed(1)}
            </span>
          ) : !opts?.hideScoreChips ? (
            <span className="rounded-full border border-slate-200 bg-slate-50 px-2.5 py-0.5 text-[11px] font-medium text-slate-500">
              {turn.eligibility_reason === 'short_backchannel'
                ? 'Từ đệm (Không chấm)'
                : turn.eligibility_reason === 'too_short'
                  ? 'Lượt nói ngắn (Không chấm)'
                  : 'Không chấm điểm'}
            </span>
          ) : null}
        </div>

        {isTeacher && !turn.scored ? (
          <p className="py-1 text-sm text-slate-800">{turn.transcript}</p>
        ) : (
          <div className="word-token-stream">
            {words.map((w, wIdx) => {
              const wKey = (w.word || '').toLowerCase().replace(/[^a-z0-9]/g, '');
              const fbStatus = wordsWithFeedback.get(wKey);
              const status = fbStatus || 'good';
              const titleText = `${w.word}${w.word_ipa ? ` · ${w.word_ipa}` : ''}${
                fbStatus ? ' (Có âm vị cần lưu ý)' : ' (Phát âm đạt chuẩn)'
              }`;
              return (
                <div key={wIdx} className={`word-token ${status}`} title={titleText}>
                  <span className="word-text">{w.word}</span>
                  {w.word_ipa && <span className="word-ipa">{w.word_ipa}</span>}
                </div>
              );
            })}
          </div>
        )}

        {feedbackItems.length > 0 && (
          <div className="clean-feedback-box mt-2.5">
            <div className="mb-1.5 flex items-center gap-1.5 text-[11px] font-semibold uppercase text-amber-800">
              <Waves className="size-3.5" />
              Gợi ý sửa phát âm
            </div>
            <div className="space-y-1 text-xs text-slate-700">
              {feedbackItems.map((fi, fIdx) => (
                <div key={fIdx} className="flex flex-wrap items-center gap-1.5">
                  <AlertCircle className="h-3.5 w-3.5 shrink-0 text-amber-600" />
                  <span className="font-bold text-slate-900">{fi.contrast}</span>
                  {fi.word && (
                    <span>
                      trong <strong>&ldquo;{fi.word}&rdquo;</strong>
                    </span>
                  )}
                  {fi.ruleName && <span className="rule-tag">{fi.ruleName}</span>}
                  {fi.tipText && <span className="italic text-slate-600">— {fi.tipText}</span>}
                </div>
              ))}
            </div>
          </div>
        )}

        {turn.audio && (
          <div className="mt-2.5 flex items-center gap-2 rounded-xl border border-slate-200 bg-slate-50 px-3 py-1.5">
            <Volume2 className="h-4 w-4 shrink-0 text-sky-600" />
            <audio controls src={turn.audio} className="h-8 w-full" />
          </div>
        )}
      </div>

      {!isTeacher && !compact && (
        <div className="hidden sm:flex h-10 w-10 shrink-0 items-center justify-center rounded-full border-2 border-sky-200 bg-sky-50 text-sky-600">
          <GraduationCap className="h-4 w-4" />
        </div>
      )}
    </div>
  );
}

export function DialogueTimeline({
  turns,
  qaGroups,
}: {
  turns: DialogueTurn[];
  qaGroups?: DialogueQaGroup[];
}) {
  const hasQaGroups = Array.isArray(qaGroups) && qaGroups.length > 0;
  const [viewMode, setViewMode] = React.useState<'qa' | 'timeline'>(hasQaGroups ? 'qa' : 'timeline');

  if (!turns || turns.length === 0) {
    return (
      <div className="rounded-2xl border border-dashed border-slate-200 bg-slate-50/70 p-6 text-center text-sm text-slate-500">
        Không có dữ liệu chi tiết từng lượt hội thoại.
      </div>
    );
  }

  const showQaView = hasQaGroups && viewMode === 'qa';

  // Compute chronological items for QA view so uncovered greeting/closing turns stay visible
  const renderQaContent = () => {
    const groups = qaGroups || [];
    const covered = new Set<number>();
    groups.forEach((g) => {
      (g.turn_ids || []).forEach((id) => {
        if (id >= 1 && id <= turns.length) covered.add(id);
      });
    });

    const timelineItems: Array<
      | { kind: 'group'; sortKey: number; group: DialogueQaGroup }
      | { kind: 'turn'; sortKey: number; idx: number; turn: DialogueTurn }
    > = [];

    for (const g of groups) {
      const validIds = (g.turn_ids || []).filter((id) => id >= 1 && id <= turns.length);
      if (validIds.length === 0) continue;
      timelineItems.push({ kind: 'group', sortKey: validIds[0], group: g });
    }
    turns.forEach((t, idx) => {
      const tid = idx + 1;
      if (!covered.has(tid)) {
        timelineItems.push({ kind: 'turn', sortKey: tid, idx, turn: t });
      }
    });
    timelineItems.sort((a, b) => a.sortKey - b.sortKey);

    return (
      <div className="space-y-4">
        {timelineItems.map((item) => {
          if (item.kind === 'turn') {
            return renderTurnBubble(item.turn, item.idx);
          }

          const g = item.group;
          const sc = g.scores;
          const nudgeSet = new Set(g.nudge_turn_ids || []);
          const childIds = (g.turn_ids || []).filter((id) => id >= 1 && id <= turns.length);
          const hasScores = Boolean(
            g.scored && sc && (sc.overall !== undefined || sc.score_total !== undefined || sc.total !== undefined),
          );
          const totalVal = sc?.overall ?? sc?.score_total ?? sc?.total ?? 0;
          const pVal = sc?.p ?? sc?.score_pronunciation ?? sc?.accuracy;
          const fcVal = sc?.fc ?? sc?.score_fluency_coherence ?? sc?.context;
          const lrVal = sc?.lr ?? sc?.score_lexical ?? sc?.lexical;
          const graVal = sc?.gra ?? sc?.score_grammar ?? sc?.grammar;

          return (
            <div
              key={`qa-${g.group_id}`}
              className="rounded-2xl border border-slate-200 bg-slate-50/50 p-3.5 sm:p-4 space-y-3"
            >
              <div className="flex flex-wrap items-start justify-between gap-2 border-b border-slate-200/80 pb-2.5">
                <div className="min-w-0 flex-1 space-y-1">
                  <div className="flex flex-wrap items-center gap-1.5">
                    <span className="rounded-md bg-blue-600 px-2 py-0.5 text-[11px] font-bold text-white">
                      Câu hỏi #{g.group_id}
                    </span>
                    {g.has_nudge && (
                      <span className="rounded-md border border-amber-200 bg-amber-50 px-2 py-0.5 text-[11px] font-semibold text-amber-800">
                        GV nhắc / gợi ý
                      </span>
                    )}
                    {g.has_hesitation && (
                      <span className="rounded-md border border-rose-200 bg-rose-50 px-2 py-0.5 text-[11px] font-semibold text-rose-700">
                        Ngập ngừng / hỏi lại
                      </span>
                    )}
                    {!g.scored && (
                      <span className="rounded-md border border-slate-200 bg-white px-2 py-0.5 text-[11px] font-medium text-slate-500">
                        Không chấm điểm
                      </span>
                    )}
                  </div>
                  {g.question_text && (
                    <p className="text-sm font-semibold text-slate-800">{g.question_text}</p>
                  )}
                </div>

                {hasScores && sc && (
                  <div className="flex flex-wrap items-center gap-1.5 text-[11px] tabular-nums shrink-0">
                    <span className="rounded-md bg-slate-900 px-2.5 py-0.5 font-semibold text-white">
                      Tổng: {Number(totalVal).toFixed(1)}
                    </span>
                    <span className="rounded-md border border-emerald-200 bg-emerald-50 px-2 py-0.5 font-semibold text-emerald-700">
                      P: {Number(pVal ?? totalVal).toFixed(1)}
                    </span>
                    <span className="rounded-md border border-blue-200 bg-blue-50 px-2 py-0.5 font-semibold text-blue-700">
                      FC: {Number(fcVal ?? totalVal).toFixed(1)}
                    </span>
                    {lrVal != null && (
                      <span className="rounded-md border border-amber-200 bg-amber-50 px-2 py-0.5 font-semibold text-amber-700">
                        LR: {Number(lrVal).toFixed(1)}
                      </span>
                    )}
                    {graVal != null && (
                      <span className="rounded-md border border-slate-200 bg-white px-2 py-0.5 font-semibold text-slate-700">
                        GRA: {Number(graVal).toFixed(1)}
                      </span>
                    )}
                  </div>
                )}
              </div>

              <div className="space-y-2.5">
                {childIds.map((tid) => {
                  const t = turns[tid - 1];
                  return renderTurnBubble(t, tid - 1, {
                    compact: true,
                    isNudge: nudgeSet.has(tid),
                    hideScoreChips: true,
                  });
                })}
              </div>
            </div>
          );
        })}
      </div>
    );
  };

  return (
    <div className="space-y-3">
      {hasQaGroups && (
        <div className="flex items-center justify-end">
          <div className="inline-flex rounded-xl border border-slate-200 bg-slate-100 p-0.5 text-xs font-semibold">
            <button
              type="button"
              onClick={() => setViewMode('qa')}
              className={`rounded-lg px-3 py-1 transition-colors ${
                viewMode === 'qa'
                  ? 'bg-white text-slate-900 shadow-sm'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Theo câu hỏi (Q&amp;A)
            </button>
            <button
              type="button"
              onClick={() => setViewMode('timeline')}
              className={`rounded-lg px-3 py-1 transition-colors ${
                viewMode === 'timeline'
                  ? 'bg-white text-slate-900 shadow-sm'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Timeline từng lượt
            </button>
          </div>
        </div>
      )}

      {showQaView ? (
        renderQaContent()
      ) : (
        <div className="timeline space-y-4">
          {turns.map((turn, idx) => renderTurnBubble(turn, idx))}
        </div>
      )}
    </div>
  );
}
