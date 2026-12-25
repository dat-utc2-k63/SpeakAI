import { apiFetch } from './apiClient';
import { getAuthHeaders } from './auth';
import type { PaginatedResult } from './pagination';
import type {
  AssessmentResultJson,
  PracticeAnswerRecord,
  PracticeSession,
  Question,
  QuestionSet,
  SessionMode,
  TaskType,
} from './types';

export async function fetchPublishedSetsPage({
  page = 1,
  pageSize = 9,
  search = '',
  examType = '',
  level = '',
}: {
  page?: number;
  pageSize?: number;
  search?: string;
  examType?: string;
  level?: string;
} = {}): Promise<PaginatedResult<QuestionSet>> {
  const params = new URLSearchParams({
    mode: 'published',
    page: String(page),
    pageSize: String(pageSize),
    search,
    examType,
    level,
  });
  return apiFetch<PaginatedResult<QuestionSet>>(`/api/question-sets?${params.toString()}`, {
    cache: 'no-store',
  });
}

export async function fetchSetWithQuestions(setId: string): Promise<QuestionSet & { questions: Question[] }> {
  const data = await apiFetch<QuestionSet & { questions: Question[] }>(
    `/api/question-sets/${encodeURIComponent(setId)}`,
    { cache: 'no-store' },
  );
  return {
    ...data,
    exam_type: data.exam_type || 'general',
    time_limit: data.time_limit || 0,
    questions: (data.questions || []).map((q) => {
      let tType = q.task_type;
      if (!tType && q.hint && typeof q.hint === 'string' && q.hint.startsWith('__META__:')) {
        try {
          const meta = JSON.parse(q.hint.slice(9)) as { task_type?: TaskType };
          if (meta.task_type) tType = meta.task_type;
        } catch {
          // ignore
        }
      }
      return {
        ...q,
        task_type: (tType || 'short_qa') as TaskType,
        prep_time: q.prep_time ?? 15,
        response_time: q.response_time ?? 45,
      };
    }),
  };
}

export async function startSession(
  _studentId: string,
  setId: string,
  mode: SessionMode = 'practice',
  options?: { assignmentId?: string | null; classId?: string | null },
): Promise<PracticeSession> {
  return apiFetch<PracticeSession>('/api/practice/sessions', {
    method: 'POST',
    body: JSON.stringify({
      set_id: setId,
      mode: mode || 'practice',
      assignment_id: options?.assignmentId || null,
      class_id: options?.classId || null,
    }),
  });
}

export async function fetchActiveSession(
  _studentId: string,
  setId: string,
  mode: SessionMode = 'practice',
  assignmentId?: string | null,
): Promise<PracticeSession | null> {
  try {
    const params = new URLSearchParams({
      action: 'active',
      setId,
      mode,
      ...(assignmentId ? { assignmentId } : {}),
    });
    const res = await apiFetch<{ session: PracticeSession | null }>(
      `/api/practice/sessions?${params.toString()}`,
      { cache: 'no-store' },
    );
    return res.session || null;
  } catch {
    return null;
  }
}

export async function cancelSession(sessionId?: string | null): Promise<void> {
  if (!sessionId) return;
  try {
    await apiFetch(`/api/practice/sessions/${encodeURIComponent(sessionId)}`, {
      method: 'DELETE',
    });
  } catch (e) {
    console.warn('Lỗi cancelSession:', e);
  }
}

export async function saveAnswer(
  sessionId: string,
  questionId: string,
  payloadInput: {
    audio_url: string | null;
    transcript: string;
    score_total: number;
    score_accuracy: number;
    score_fluency: number;
    score_prosodic: number;
    score_grammar: number | null;
    score_context: number | null;
    score_lexical: number | null;
    result_json: AssessmentResultJson | null;
  },
): Promise<PracticeAnswerRecord> {
  return apiFetch<PracticeAnswerRecord>(
    `/api/practice/sessions/${encodeURIComponent(sessionId)}`,
    {
      method: 'POST',
      body: JSON.stringify({
        action: 'save_answer',
        question_id: questionId,
        ...payloadInput,
      }),
    },
  );
}

export function calculateBandScore(scoreBand9: number, examType = 'general') {
  const s = Math.max(0, Math.min(9, scoreBand9 || 0));

  if (examType === 'ielts') {
    const band = s <= 0 ? 0 : Math.min(9.0, Math.max(1.0, Math.round(s * 2) / 2));

    let desc = 'Cần cải thiện';
    if (band >= 8.0) desc = 'Rất tốt / Thành thạo';
    else if (band >= 7.0) desc = 'Tốt';
    else if (band >= 6.0) desc = 'Khá';
    else if (band >= 5.0) desc = 'Trung bình';

    return {
      band: `Band ${band.toFixed(1)}`,
      badgeClass: band >= 7.0 ? 'badge-ielts-high' : band >= 6.0 ? 'badge-ielts-mid' : 'badge-ielts-low',
      title: 'IELTS Speaking',
      description: desc,
      rawBand: band,
    };
  }

  if (examType === 'vstep') {
    let level = 'A2';
    let desc = 'Sơ cấp (Chưa đạt B1)';
    let badgeClass = 'badge-vstep-a2';

    if (s >= 7.5) {
      level = 'Bậc 5 / C1';
      desc = 'Cao cấp (C1 - Thành thạo)';
      badgeClass = 'badge-vstep-c1';
    } else if (s >= 5.5) {
      level = 'Bậc 4 / B2';
      desc = 'Trung cấp cao (B2 - Đạt chuẩn)';
      badgeClass = 'badge-vstep-b2';
    } else if (s >= 4.0) {
      level = 'Bậc 3 / B1';
      desc = 'Trung cấp (B1 - Đạt chuẩn)';
      badgeClass = 'badge-vstep-b1';
    }

    return {
      band: `VSTEP ${level}`,
      badgeClass,
      title: 'VSTEP Speaking (B1-B2-C1)',
      description: desc,
      rawBand: level,
    };
  }

  if (examType === 'toeic') {
    let toeicScore = Math.round((s / 9) * 200);
    toeicScore = Math.min(200, Math.max(0, Math.round(toeicScore / 10) * 10));
    let level = 3;
    let desc = 'Level 1-3 (0-70) - Cần cải thiện';

    if (toeicScore >= 190) {
      level = 8;
      desc = 'Level 8 (190-200) - Xuất sắc';
    } else if (toeicScore >= 160) {
      level = 7;
      desc = 'Level 7 (160-180) - Tốt';
    } else if (toeicScore >= 130) {
      level = 6;
      desc = 'Level 6 (130-150) - Khá';
    } else if (toeicScore >= 110) {
      level = 5;
      desc = 'Level 5 (110-120) - Trung bình';
    } else if (toeicScore >= 80) {
      level = 4;
      desc = 'Level 4 (80-100) - Cơ bản';
    }

    return {
      band: `${toeicScore}/200 (Level ${level})`,
      badgeClass: level >= 7 ? 'badge-toeic-high' : level >= 5 ? 'badge-toeic-mid' : 'badge-toeic-low',
      title: 'TOEIC Speaking',
      description: desc,
      rawBand: toeicScore,
    };
  }

  let rank = 'Sơ cấp (Cần rèn luyện)';
  if (s >= 7.5) rank = 'Xuất sắc';
  else if (s >= 6.5) rank = 'Tốt';
  else if (s >= 5.0) rank = 'Khá';

  return {
    band: `${s.toFixed(1)} / 9.0`,
    badgeClass: s >= 7.0 ? 'badge-general-high' : s >= 5.0 ? 'badge-general-mid' : 'badge-general-low',
    title: 'Speaking Tổng quát',
    description: rank,
    rawBand: s,
  };
}

export async function completeSession(sessionId: string, examBand: string | null = null) {
  return apiFetch<{
    score_total: number;
    score_accuracy: number;
    score_fluency: number;
    score_prosodic: number;
    score_grammar: number | null;
    score_context: number | null;
    score_lexical: number | null;
    exam_band: string | null;
  }>(`/api/practice/sessions/${encodeURIComponent(sessionId)}`, {
    method: 'POST',
    body: JSON.stringify({
      action: 'complete',
      exam_band: examBand,
    }),
  });
}

export async function fetchSessionHistoryPage(
  studentId: string,
  {
    page = 1,
    pageSize = 8,
    search = '',
    mode = 'all',
  }: {
    page?: number;
    pageSize?: number;
    search?: string;
    mode?: 'all' | SessionMode;
  } = {},
): Promise<PaginatedResult<PracticeSession>> {
  const params = new URLSearchParams({
    action: 'history',
    studentId,
    page: String(page),
    pageSize: String(pageSize),
    search,
    mode,
  });
  return apiFetch<PaginatedResult<PracticeSession>>(`/api/practice/sessions?${params.toString()}`, {
    cache: 'no-store',
  });
}

export async function fetchSessionDetail(sessionId: string): Promise<PracticeSession> {
  return apiFetch<PracticeSession>(`/api/practice/sessions/${encodeURIComponent(sessionId)}`, {
    cache: 'no-store',
  });
}

export async function uploadPracticeAudio(
  _studentId: string,
  audioBlob: Blob,
  filename: string,
): Promise<string> {
  const form = new FormData();
  form.append('folder', 'practice');
  form.append('filename', filename);
  form.append('unique', 'true');
  form.append('file', audioBlob, filename);

  const res = await apiFetch<{ url: string }>('/api/media/upload', {
    method: 'POST',
    body: form,
  });
  return res.url;
}

export async function detectVoiceActivity(
  audioBlob: Blob,
  options: {
    minSpeechDuration?: number;
    speechRmsThreshold?: number;
    minPeakAmp?: number;
  } = {},
) {
  const minSpeechDuration = options.minSpeechDuration ?? 0.25;
  const speechRmsThreshold = options.speechRmsThreshold ?? 0.006;
  const minPeakAmp = options.minPeakAmp ?? 0.012;

  if (!audioBlob || audioBlob.size === 0) {
    return {
      hasVoice: false,
      speechDurationSec: 0,
      totalDurationSec: 0,
      maxRms: 0,
      avgRms: 0,
      peakAmp: 0,
      reason: 'File ghi âm rỗng',
    };
  }

  const AudioContextClass =
    typeof window !== 'undefined'
      ? window.AudioContext || (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext
      : undefined;

  if (!AudioContextClass) {
    return {
      hasVoice: true,
      speechDurationSec: 1.0,
      totalDurationSec: 1.0,
      maxRms: 0.1,
      avgRms: 0.05,
      peakAmp: 0.1,
      reason: 'Web Audio API không hỗ trợ, cho phép pass',
    };
  }

  const audioCtx = new AudioContextClass();
  try {
    const arrayBuffer = await audioBlob.arrayBuffer();
    const audioBuffer = await audioCtx.decodeAudioData(arrayBuffer);

    const sampleRate = audioBuffer.sampleRate;
    const totalDurationSec = audioBuffer.duration;

    if (totalDurationSec < 0.4) {
      return {
        hasVoice: false,
        speechDurationSec: 0,
        totalDurationSec: Number(totalDurationSec.toFixed(2)),
        maxRms: 0,
        avgRms: 0,
        peakAmp: 0,
        reason: 'Thời lượng ghi âm quá ngắn (< 0.4s)',
      };
    }

    const channelData = audioBuffer.getChannelData(0);
    const frameSamples = Math.floor(sampleRate * 0.025);
    const hopSamples = Math.floor(sampleRate * 0.01);
    const hopSec = hopSamples / sampleRate;

    let speechFrames = 0;
    let totalFrames = 0;
    let maxRms = 0;
    let sumRms = 0;
    let peakAmp = 0;

    for (let i = 0; i <= channelData.length - frameSamples; i += hopSamples) {
      let sumSq = 0;
      for (let j = 0; j < frameSamples; j++) {
        const s = channelData[i + j];
        sumSq += s * s;
        const absVal = Math.abs(s);
        if (absVal > peakAmp) peakAmp = absVal;
      }
      const rms = Math.sqrt(sumSq / frameSamples);
      if (rms > maxRms) maxRms = rms;
      sumRms += rms;
      totalFrames++;

      if (rms >= speechRmsThreshold) speechFrames++;
    }

    const avgRms = totalFrames > 0 ? sumRms / totalFrames : 0;
    const speechDurationSec = speechFrames * hopSec;

    const hasVoice =
      peakAmp >= minPeakAmp &&
      maxRms >= speechRmsThreshold * 1.25 &&
      speechDurationSec >= minSpeechDuration;

    let reason = hasVoice ? 'Phát hiện giọng nói hợp lệ' : 'Không phát hiện giọng nói';
    if (!hasVoice) {
      if (peakAmp < minPeakAmp) {
        reason = 'Âm lượng mic quá nhỏ hoặc micro đang bị tắt tiếng';
      } else if (speechDurationSec < minSpeechDuration) {
        reason = `Thời lượng nói quá ngắn (${speechDurationSec.toFixed(1)}s)`;
      } else {
        reason = 'Chưa nghe rõ giọng nói trong bản ghi âm';
      }
    }

    return {
      hasVoice,
      speechDurationSec: Number(speechDurationSec.toFixed(2)),
      totalDurationSec: Number(totalDurationSec.toFixed(2)),
      maxRms: Number(maxRms.toFixed(4)),
      avgRms: Number(avgRms.toFixed(4)),
      peakAmp: Number(peakAmp.toFixed(4)),
      reason,
    };
  } catch {
    return {
      hasVoice: true,
      speechDurationSec: 1.0,
      totalDurationSec: 1.0,
      maxRms: 0.1,
      avgRms: 0.05,
      peakAmp: 0.1,
      reason: 'Không thể đọc dữ liệu âm thanh',
    };
  } finally {
    try {
      await audioCtx.close();
    } catch {
      // ignore
    }
  }
}

export async function assessSingleAnswer(
  apiUrl: string,
  audioBlob: Blob,
  options: { taskType?: string; referenceText?: string } = {},
): Promise<AssessmentResultJson> {
  const formData = new FormData();
  formData.append('audio', audioBlob, 'practice_answer.webm');
  if (options.taskType) formData.append('task_type', options.taskType);
  if (options.referenceText) formData.append('reference_text', options.referenceText);

  const cleanApi = apiUrl.trim().replace(/\/+$/, '');
  const authHeaders = await getAuthHeaders();
  const startRes = await fetch(`${cleanApi}/assess_practice`, {
    method: 'POST',
    credentials: 'include',
    headers: authHeaders,
    body: formData,
  });

  if (!startRes.ok) {
    const errJson = (await startRes.json().catch(() => null)) as { error?: string; detail?: string } | null;
    throw new Error(
      errJson?.error || errJson?.detail || 'Không thể gửi bản thu âm để chấm điểm. Vui lòng thử lại.',
    );
  }

  const startData = (await startRes.json()) as { success?: boolean; task_id?: string; error?: string };
  if (!startData.success || !startData.task_id) {
    throw new Error(startData.error || 'Không thể bắt đầu chấm điểm bài nói. Vui lòng thử lại.');
  }

  const taskId = startData.task_id;
  while (true) {
    await new Promise((r) => setTimeout(r, 2000));
    const statusRes = await fetch(`${cleanApi}/assess_status/${taskId}`, {
      credentials: 'include',
      headers: await getAuthHeaders(),
    });
    if (!statusRes.ok) {
      const errJson = (await statusRes.json().catch(() => null)) as { error?: string; detail?: string } | null;
      throw new Error(
        errJson?.error || errJson?.detail || 'Mất kết nối trong khi kiểm tra kết quả chấm bài.',
      );
    }
    const statusData = (await statusRes.json()) as {
      success?: boolean;
      error?: string;
      data?: { status?: string; result?: AssessmentResultJson; error?: string };
    };
    if (!statusData.success) {
      throw new Error(statusData.error || 'Không thể lấy kết quả chấm bài. Vui lòng thử lại.');
    }

    const task = statusData.data;
    if (task?.status === 'completed' && task.result) return task.result;
    if (task?.status === 'error') {
      throw new Error(task.error || 'Không thể hoàn tất chấm điểm câu trả lời. Vui lòng thử lại.');
    }
  }
}

export async function submitTeacherReview(sessionId: string, comment: string) {
  return apiFetch<PracticeSession>(`/api/practice/sessions/${encodeURIComponent(sessionId)}`, {
    method: 'POST',
    body: JSON.stringify({
      action: 'review',
      comment: (comment || '').trim(),
    }),
  });
}

let sharedAudioCtx: AudioContext | null = null;
function getAudioContext(): AudioContext | null {
  if (typeof window === 'undefined') return null;
  if (!sharedAudioCtx) {
    const Ctor =
      window.AudioContext || (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (Ctor) sharedAudioCtx = new Ctor();
  }
  if (sharedAudioCtx && sharedAudioCtx.state === 'suspended') {
    sharedAudioCtx.resume().catch(() => {});
  }
  return sharedAudioCtx;
}

export function playBeep(freq = 880, duration = 0.2, type: OscillatorType = 'sine') {
  try {
    const ctx = getAudioContext();
    if (!ctx) return;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = type;
    osc.frequency.setValueAtTime(freq, ctx.currentTime);
    gain.gain.setValueAtTime(0.15, ctx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + duration);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start();
    osc.stop(ctx.currentTime + duration);
  } catch {
    // ignore beep error
  }
}

export function playStartTone() {
  playBeep(880, 0.15);
  setTimeout(() => playBeep(1174, 0.25), 180);
}

export function playEndTone() {
  playBeep(440, 0.35, 'triangle');
}
