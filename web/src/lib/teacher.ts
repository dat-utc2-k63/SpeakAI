import { apiFetch } from './apiClient';
import type { PaginatedResult } from './pagination';
import type {
  Assessment,
  AssessmentResultJson,
  Profile,
} from './types';

export async function fetchMyStudentIds(teacherId: string): Promise<string[]> {
  const params = new URLSearchParams({ action: 'student-ids', teacherId });
  const res = await apiFetch<{ ids: string[] }>(`/api/teacher/analytics?${params.toString()}`, {
    cache: 'no-store',
  });
  return res.ids || [];
}

export async function fetchTeacherStudentOptions(teacherId: string): Promise<Profile[]> {
  const params = new URLSearchParams({ action: 'student-options', teacherId });
  const res = await apiFetch<{ items: Profile[] }>(`/api/teacher/analytics?${params.toString()}`, {
    cache: 'no-store',
  });
  return res.items || [];
}

export async function fetchTeacherStats(teacherId: string) {
  const params = new URLSearchParams({ action: 'stats', teacherId });
  return apiFetch<{
    studentCount: number;
    assessmentCount: number;
    questionSetsCount: number;
    avgScore: string;
  }>(`/api/teacher/analytics?${params.toString()}`, { cache: 'no-store' });
}

export interface ClassSkillAnalytics {
  avgAccuracy: number | null;
  avgContext: number | null;
  avgLexical: number | null;
  avgGrammar: number | null;
  distribution: {
    excellent: number;
    good: number;
    fair: number;
    needsWork: number;
  };
  totalRecords: number;
}

export async function fetchTeacherClassAnalytics(
  teacherId: string,
  studentIds: string[],
  classIds?: string[],
): Promise<ClassSkillAnalytics> {
  const params = new URLSearchParams({
    action: 'class-analytics',
    teacherId,
    studentIds: studentIds.join(','),
    ...(classIds ? { classIds: classIds.join(',') } : {}),
  });
  return apiFetch<ClassSkillAnalytics>(`/api/teacher/analytics?${params.toString()}`, {
    cache: 'no-store',
  });
}

export async function createAssessment(
  _teacherId: string,
  studentId: string,
  audioUrl: string,
  options?: { classId?: string | null; lessonId?: string | null },
): Promise<Assessment> {
  return apiFetch<Assessment>('/api/assessments', {
    method: 'POST',
    body: JSON.stringify({
      student_id: studentId,
      audio_url: audioUrl,
      saved: false,
      class_id: options?.classId || null,
      lesson_id: options?.lessonId || null,
    }),
  });
}

export async function createAndSaveAssessment(payload: {
  teacherId: string;
  studentId: string;
  audioUrl: string;
  classId?: string | null;
  lessonId?: string | null;
  score_total: number;
  score_accuracy: number;
  score_fluency: number;
  score_prosodic: number;
  score_grammar?: number | null;
  score_context?: number | null;
  score_lexical?: number | null;
  llm_feedback?: string | null;
  result_json: AssessmentResultJson;
  title?: string;
}): Promise<Assessment> {
  const finalJson: AssessmentResultJson = { ...(payload.result_json || {}), title: payload.title };
  return apiFetch<Assessment>('/api/assessments', {
    method: 'POST',
    body: JSON.stringify({
      student_id: payload.studentId,
      audio_url: payload.audioUrl,
      class_id: payload.classId || null,
      lesson_id: payload.lessonId || null,
      saved: true,
      score_total: payload.score_total,
      score_accuracy: payload.score_accuracy,
      score_fluency: payload.score_fluency,
      score_prosodic: payload.score_prosodic,
      score_grammar: payload.score_grammar ?? null,
      score_context: payload.score_context ?? null,
      score_lexical: payload.score_lexical ?? null,
      llm_feedback: payload.llm_feedback || null,
      result_json: finalJson,
    }),
  });
}

export async function uploadConversationAudio(_teacherId: string, file: File): Promise<string> {
  const form = new FormData();
  form.append('folder', 'conversations');
  form.append('filename', file.name || 'conversation.wav');
  form.append('unique', 'true');
  form.append('file', file);

  const res = await apiFetch<{ url: string }>('/api/media/upload', {
    method: 'POST',
    body: form,
  });
  return res.url;
}

export async function uploadAudioUrlToMedia(
  _teacherId: string,
  url: string,
  suffix: string,
): Promise<string> {
  try {
    const res = await apiFetch<{ url?: string }>('/api/media/upload', {
      method: 'POST',
      body: JSON.stringify({ url, suffix }),
    });
    return res.url || url;
  } catch (err) {
    console.error('Lỗi upload url:', url, err);
    return url;
  }
}

export async function uploadAudioUrlsBatchToMedia(
  items: Array<{ url: string; suffix: string }>,
): Promise<string[]> {
  if (!items || items.length === 0) return [];
  try {
    const res = await apiFetch<{ urls?: string[] }>('/api/media/upload', {
      method: 'POST',
      body: JSON.stringify({ items }),
    });
    if (Array.isArray(res.urls) && res.urls.length === items.length) {
      return res.urls;
    }
    return items.map((item) => item.url);
  } catch (err) {
    console.error('Lỗi batch upload clips:', err);
    return items.map((item) => item.url);
  }
}

// Legacy alias kept for caller compatibility
export const uploadAudioUrlToSupabase = uploadAudioUrlToMedia;

export async function saveAssessment(
  assessmentId: string,
  resultData: {
    score_total: number;
    score_accuracy: number;
    score_fluency: number;
    score_prosodic: number;
    score_grammar?: number | null;
    score_context?: number | null;
    score_lexical?: number | null;
    llm_feedback?: string | null;
    result_json: AssessmentResultJson;
    title?: string;
  },
): Promise<void> {
  const finalJson: AssessmentResultJson = { ...(resultData.result_json || {}), title: resultData.title };
  await apiFetch('/api/assessments', {
    method: 'PATCH',
    body: JSON.stringify({
      id: assessmentId,
      score_total: resultData.score_total,
      score_accuracy: resultData.score_accuracy,
      score_fluency: resultData.score_fluency,
      score_prosodic: resultData.score_prosodic,
      score_grammar: resultData.score_grammar ?? null,
      score_context: resultData.score_context ?? null,
      score_lexical: resultData.score_lexical ?? null,
      llm_feedback: resultData.llm_feedback || null,
      result_json: finalJson,
    }),
  });
}

export async function fetchSavedAssessmentsPage(
  _teacherId: string,
  {
    page = 1,
    pageSize = 8,
    search = '',
  }: { page?: number; pageSize?: number; search?: string } = {},
): Promise<PaginatedResult<Assessment>> {
  const params = new URLSearchParams({
    scope: 'teacher',
    page: String(page),
    pageSize: String(pageSize),
    search,
  });
  return apiFetch<PaginatedResult<Assessment>>(`/api/assessments?${params.toString()}`, {
    cache: 'no-store',
  });
}

export async function deleteAssessment(assessmentId: string): Promise<void> {
  await apiFetch(`/api/assessments?id=${encodeURIComponent(assessmentId)}`, {
    method: 'DELETE',
  });
}
