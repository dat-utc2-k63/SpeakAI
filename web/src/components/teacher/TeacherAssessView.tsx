'use client';

import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowLeftRight,
  BarChart3,
  Check,
  CheckCircle2,
  CloudUpload,
  Database,
  History,
  Loader2,
  Mic,
  RotateCcw,
  Save,
  Search,
  Trash2,
  X,
} from 'lucide-react';
import { getAuthHeaders } from '@/lib/auth';
import { evaluateConversationWithAi } from '@/lib/aiEval';
import {
  fetchClassLessons,
  fetchClassMembers,
  fetchMyManagedClasses,
} from '@/lib/classes';
import {
  createAndSaveAssessment,
  deleteAssessment,
  fetchSavedAssessmentsPage,
  uploadAudioUrlToMedia,
  uploadConversationAudio,
} from '@/lib/teacher';
import {
  formatFriendlyStep,
  getIeltsBandLabel,
  hasVoiceEnrolled,
  parseVoiceEmbeddings,
} from '@/lib/utils';
import { Modal } from '@/components/ui/Modal';
import { Pagination } from '@/components/ui/Pagination';
import { useToast } from '@/components/ToastProvider';
import {
  IeltsCriteriaList,
  PageHeader,
  ScoreRingGauge,
  SkillRadarChart,
} from '@/components/ui/AnalyticsCharts';
import { ComprehensiveAiFeedback, DialogueTimeline } from '@/components/AiFeedbackBlocks';
import { AssessmentCard, AssessmentDetailModal } from '@/components/AssessmentDetailModal';
import type {
  AiEvalResult,
  Assessment,
  AssessmentResultJson,
  ClassRecord,
  DialogueTurn,
  LessonRecord,
  Profile,
  PronunciationScores,
  ReviewTurn,
} from '@/lib/types';

interface TeacherAssessViewProps {
  currentUser: Profile;
  students: Profile[];
  gpuUrl: string;
  initialClassId?: string;
  initialLessonId?: string;
  onNavigateProfile: () => void;
  onChanged?: () => void;
}

const HISTORY_PAGE_SIZE = 8;

function formatTimeSec(sec: number): string {
  const safe = Math.max(0, Math.floor(sec || 0));
  const m = Math.floor(safe / 60);
  const s = safe % 60;
  return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
}

function resolvePlayableAudioUrl(rawUrl: string | null | undefined, cleanApi: string): string | undefined {
  if (!rawUrl) return undefined;
  if (rawUrl.startsWith('/audio/') && cleanApi) {
    return `${cleanApi}${rawUrl}`;
  }
  const localMatch = rawUrl.match(/^https?:\/\/(?:127\.0\.0\.1|localhost)(?::\d+)?(\/audio\/.*)$/i);
  if (localMatch && cleanApi) {
    return `${cleanApi}${localMatch[1]}`;
  }
  return rawUrl;
}

export function TeacherAssessView({
  currentUser,
  students,
  gpuUrl,
  initialClassId = '',
  initialLessonId = '',
  onNavigateProfile,
  onChanged,
}: TeacherAssessViewProps) {
  const { showToast } = useToast();
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const [subTab, setSubTab] = useState<'new' | 'history'>('new');

  // Optional Class & Lesson context
  const [myClasses, setMyClasses] = useState<ClassRecord[]>([]);
  const [selectedClassId, setSelectedClassId] = useState(initialClassId);
  const [classLessons, setClassLessons] = useState<LessonRecord[]>([]);
  const [selectedLessonId, setSelectedLessonId] = useState(initialLessonId);
  const [classStudentIds, setClassStudentIds] = useState<Set<string> | null>(null);
  const [studentActiveClassMap, setStudentActiveClassMap] = useState<Record<string, string[]>>({});

  useEffect(() => {
    let cancelled = false;
    fetchMyManagedClasses(currentUser.id, currentUser.role === 'admin' ? 'admin' : 'teacher')
      .then(async (list) => {
        if (cancelled) return;
        setMyClasses(list);
        const activeClasses = list.filter((c) => c.status === 'active');
        if (activeClasses.length === 0) {
          setStudentActiveClassMap({});
          return;
        }
        const memberLists = await Promise.all(
          activeClasses.map((c) => fetchClassMembers(c.id).catch(() => [])),
        );
        if (cancelled) return;
        const map: Record<string, string[]> = {};
        activeClasses.forEach((cls, idx) => {
          for (const m of memberLists[idx] || []) {
            if (m.member_role === 'student' && m.status === 'active') {
              if (!map[m.user_id]) map[m.user_id] = [];
              if (!map[m.user_id].includes(cls.id)) map[m.user_id].push(cls.id);
            }
          }
        });
        setStudentActiveClassMap(map);
      })
      .catch(() => {
        if (!cancelled) {
          setMyClasses([]);
          setStudentActiveClassMap({});
        }
      });
    return () => {
      cancelled = true;
    };
  }, [currentUser.id, currentUser.role]);

  useEffect(() => {
    if (!selectedClassId) {
      setClassLessons([]);
      setSelectedLessonId('');
      setClassStudentIds(null);
      return;
    }
    let cancelled = false;
    Promise.all([fetchClassLessons(selectedClassId), fetchClassMembers(selectedClassId)])
      .then(([lessons, members]) => {
        if (cancelled) return;
        setClassLessons(lessons);
        const sIds = new Set(
          members
            .filter((m) => m.member_role === 'student' && m.status !== 'dropped')
            .map((m) => m.user_id),
        );
        setClassStudentIds(sIds);
      })
      .catch(() => {
        if (cancelled) return;
        setClassLessons([]);
        setClassStudentIds(null);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedClassId]);

  const visibleStudents = useMemo(() => {
    if (!classStudentIds) return students;
    return students.filter((s) => classStudentIds.has(s.id));
  }, [classStudentIds, students]);

  // New Assessment State
  const [audioFile, setAudioFile] = useState<File | null>(null);
  const [audioObjectUrl, setAudioObjectUrl] = useState<string | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const [selectedStudentId, setSelectedStudentId] = useState('');
  const [scoreTeacher, setScoreTeacher] = useState(false);
  const [requireReview, setRequireReview] = useState(true);

  const [processing, setProcessing] = useState(false);
  const [stepLabel, setStepLabel] = useState('');
  const [reviewTaskId, setReviewTaskId] = useState<string | null>(null);
  const [reviewTurns, setReviewTurns] = useState<ReviewTurn[]>([]);
  const [originalReviewMap, setOriginalReviewMap] = useState<Record<number, { role: 'teacher' | 'student'; transcript: string }>>({});
  const [confirmingReview, setConfirmingReview] = useState(false);
  const pendingAudioFileRef = useRef<File | null>(null);
  const [analysisResult, setAnalysisResult] = useState<AssessmentResultJson | null>(null);
  const [aiEval, setAiEval] = useState<AiEvalResult | null>(null);
  const [speakerView, setSpeakerView] = useState<'student' | 'teacher'>('student');
  const [customTitle, setCustomTitle] = useState('');
  const [savingResult, setSavingResult] = useState(false);

  // History State (server-paginated)
  const [historyData, setHistoryData] = useState<{ items: Assessment[]; total: number }>({
    items: [],
    total: 0,
  });
  const [historyPage, setHistoryPage] = useState(1);
  const [loadingHistory, setLoadingHistory] = useState(false);
  const [historySearch, setHistorySearch] = useState('');
  const [debouncedHistorySearch, setDebouncedHistorySearch] = useState('');
  const historyReqSeq = useRef(0);
  const [detailAssessment, setDetailAssessment] = useState<Assessment | null>(null);
  const [deletingAssessment, setDeletingAssessment] = useState<Assessment | null>(null);
  const [deletingBusy, setDeletingBusy] = useState(false);

  useEffect(() => {
    const t = window.setTimeout(() => {
      setDebouncedHistorySearch(historySearch);
      setHistoryPage(1);
    }, 300);
    return () => window.clearTimeout(t);
  }, [historySearch]);

  const loadHistory = useCallback(async () => {
    const seq = ++historyReqSeq.current;
    setLoadingHistory(true);
    try {
      const res = await fetchSavedAssessmentsPage(currentUser.id, {
        page: historyPage,
        pageSize: HISTORY_PAGE_SIZE,
        search: debouncedHistorySearch,
      });
      if (seq !== historyReqSeq.current) return;
      if (res.items.length === 0 && historyPage > 1 && res.total > 0) {
        setHistoryPage(historyPage - 1);
        return;
      }
      setHistoryData({ items: res.items, total: res.total });
    } catch (err) {
      if (seq === historyReqSeq.current) {
        showToast(err instanceof Error ? err.message : 'Lỗi tải lịch sử chấm', 'danger');
      }
    } finally {
      if (seq === historyReqSeq.current) setLoadingHistory(false);
    }
  }, [currentUser.id, historyPage, debouncedHistorySearch, showToast]);

  useEffect(() => {
    loadHistory();
  }, [loadHistory]);

  const handleDiscardResult = () => {
    pendingAudioFileRef.current = null;
    setAnalysisResult(null);
    setAiEval(null);
    setCustomTitle('');
  };

  const handleSelectFile = (file?: File | null) => {
    if (!file) return;
    if (audioObjectUrl) URL.revokeObjectURL(audioObjectUrl);
    setAudioFile(file);
    setAudioObjectUrl(URL.createObjectURL(file));
  };

  const handleClearAudio = () => {
    if (audioObjectUrl) URL.revokeObjectURL(audioObjectUrl);
    setAudioFile(null);
    setAudioObjectUrl(null);
    if (fileInputRef.current) fileInputRef.current.value = '';
  };

  const teacherEmb = useMemo(() => parseVoiceEmbeddings(currentUser), [currentUser]);
  const selectedStudent = useMemo(
    () => students.find((s) => s.id === selectedStudentId) || null,
    [students, selectedStudentId],
  );
  const studentEmb = useMemo(() => parseVoiceEmbeddings(selectedStudent), [selectedStudent]);

  const finalizeScoredResult = useCallback(
    async (gpuResult: AssessmentResultJson, ragSavedCount = 0) => {
      if (!selectedStudent) return;
      setStepLabel('Đang tổng hợp điểm số và nhận xét chi tiết cho Học viên...');
      const turns: DialogueTurn[] = gpuResult.dialogue?.turns || gpuResult.turns || [];
      const baseScores: Partial<PronunciationScores> = gpuResult.student?.scores || {
        total: 0,
        accuracy: 0,
        fluency: 0,
        prosodic: 0,
      };

      const evalRes = await evaluateConversationWithAi({
        dialogueTurns: turns,
        pronunciationScores: baseScores,
        gpuUrlFallback: gpuUrl,
      });

      pendingAudioFileRef.current = audioFile;
      setAnalysisResult(gpuResult);
      setAiEval(evalRes);
      setCustomTitle(`Hội thoại 1-1 · ${selectedStudent.full_name}`);
      if (ragSavedCount > 0) {
        showToast(
          `Chấm điểm hoàn tất! Đã lưu ${ragSavedCount} đoạn transcript đã sửa vào Qdrant RAG.`,
          'success',
        );
      } else {
        showToast('Phân tích hội thoại & chấm điểm hoàn tất! Nhấn "Lưu vào Lịch sử" nếu muốn lưu.', 'success');
      }
    },
    [audioFile, gpuUrl, selectedStudent, showToast],
  );

  const pollAssessmentUntilPauseOrDone = useCallback(
    async (taskId: string, cleanApi: string, userRole: string) => {
      while (true) {
        await new Promise((r) => setTimeout(r, 2000));
        const pollRes = await fetch(`${cleanApi}/assess_status/${taskId}`, {
          headers: await getAuthHeaders(userRole),
        });
        const pollJson = (await pollRes.json().catch(() => ({}))) as {
          success?: boolean;
          error?: string;
          detail?: string;
          data?: {
            status?: string;
            step?: string;
            result?: AssessmentResultJson;
            review_turns?: ReviewTurn[];
            rag_saved_count?: number;
            error?: string;
          };
        };
        if (!pollRes.ok || !pollJson.success) {
          throw new Error(pollJson.error || pollJson.detail || 'Lỗi kiểm tra tiến độ chấm bài');
        }
        const task = pollJson.data || {};
        if (task.step) setStepLabel(formatFriendlyStep(task.step));
        if (task.status === 'awaiting_review' && Array.isArray(task.review_turns)) {
          return {
            kind: 'awaiting_review' as const,
            reviewTurns: task.review_turns,
          };
        }
        if (task.status === 'completed' && task.result) {
          return {
            kind: 'completed' as const,
            result: task.result,
            ragSavedCount: Number(task.rag_saved_count || 0),
          };
        }
        if (task.status === 'error') {
          throw new Error(task.error || 'Không thể xử lý bản ghi âm. Vui lòng thử lại.');
        }
        if (task.status === 'cancelled') {
          throw new Error('Tác vụ đã bị hủy.');
        }
      }
    },
    [],
  );

  const handleRunAssessment = async () => {
    if (!gpuUrl.trim()) {
      showToast('Hệ thống chấm điểm hiện chưa sẵn sàng. Vui lòng thử lại sau.', 'danger');
      return;
    }
    if (!teacherEmb) {
      showToast('Bạn chưa đăng ký mẫu giọng nói Giáo viên trong Hồ sơ.', 'danger');
      return;
    }
    if (!selectedStudent || !studentEmb) {
      showToast('Vui lòng chọn Học viên đã có mẫu giọng nói.', 'danger');
      return;
    }
    if (!audioFile) {
      showToast('Vui lòng chọn file âm thanh hội thoại 1-1!', 'danger');
      return;
    }

    pendingAudioFileRef.current = audioFile;
    setProcessing(true);
    setReviewTaskId(null);
    setReviewTurns([]);
    setOriginalReviewMap({});
    setAnalysisResult(null);
    setAiEval(null);
    setSpeakerView('student');
    setStepLabel('Đang tải bản ghi hội thoại lên để phân tích...');

    try {
      const formData = new FormData();
      formData.append('audio', audioFile);
      formData.append('teacher_embeddings_json', JSON.stringify(teacherEmb));
      formData.append('student_embeddings_json', JSON.stringify(studentEmb));
      formData.append('score_teacher', scoreTeacher ? 'true' : 'false');
      formData.append('require_review', requireReview ? 'true' : 'false');

      const cleanApi = gpuUrl.trim().replace(/\/+$/, '');
      const userRole = currentUser?.role || 'teacher';
      const startRes = await fetch(`${cleanApi}/assess_start`, {
        method: 'POST',
        headers: await getAuthHeaders(userRole),
        body: formData,
      });

      const startJson = (await startRes.json().catch(() => ({}))) as {
        success?: boolean;
        task_id?: string;
        error?: string;
        detail?: string;
      };
      if (!startRes.ok || !startJson.success || !startJson.task_id) {
        throw new Error(
          startJson.error || startJson.detail || 'Không thể gửi bản ghi âm để chấm điểm. Vui lòng thử lại.',
        );
      }

      const taskId = startJson.task_id;
      const pollOutcome = await pollAssessmentUntilPauseOrDone(taskId, cleanApi, userRole);

      if (pollOutcome.kind === 'awaiting_review') {
        const origMap: Record<number, { role: 'teacher' | 'student'; transcript: string }> = {};
        const editableTurns: ReviewTurn[] = pollOutcome.reviewTurns.map((t) => {
          const normRole = t.role === 'teacher' ? 'teacher' : 'student';
          origMap[t.turn_id] = { role: normRole, transcript: t.transcript || '' };
          return {
            ...t,
            role: normRole,
            transcript: t.transcript || '',
            deleted: false,
          };
        });
        setReviewTaskId(taskId);
        setReviewTurns(editableTurns);
        setOriginalReviewMap(origMap);
        showToast(
          `Đã nhận diện ${editableTurns.length} lượt nói. Vui lòng kiểm tra & sửa transcript nếu cần rồi bấm "Xác nhận & Chấm điểm".`,
          'info',
        );
        return;
      }

      await finalizeScoredResult(pollOutcome.result, pollOutcome.ragSavedCount);
    } catch (err) {
      showToast(err instanceof Error ? err.message : 'Lỗi chấm hội thoại', 'danger');
    } finally {
      setProcessing(false);
    }
  };

  const handleUpdateReviewTurn = (turnId: number, patch: Partial<ReviewTurn>) => {
    setReviewTurns((prev) => prev.map((t) => (t.turn_id === turnId ? { ...t, ...patch } : t)));
  };

  const handleResetReviewTurn = (turnId: number) => {
    const orig = originalReviewMap[turnId];
    if (!orig) return;
    handleUpdateReviewTurn(turnId, {
      role: orig.role,
      transcript: orig.transcript,
      deleted: false,
    });
  };

  const handleConfirmReview = async () => {
    if (!reviewTaskId || confirmingReview) return;
    const activeTurns = reviewTurns.filter((t) => !t.deleted && t.transcript.trim().length > 0);
    if (activeTurns.length === 0) {
      showToast('Cần giữ lại ít nhất 1 lượt nói có nội dung để chấm điểm.', 'danger');
      return;
    }

    const cleanApi = gpuUrl.trim().replace(/\/+$/, '');
    const userRole = currentUser?.role || 'teacher';
    const currentTaskId = reviewTaskId;

    setConfirmingReview(true);
    setProcessing(true);
    setStepLabel('Đang lưu các đoạn transcript đã sửa vào RAG và bắt đầu chấm điểm...');

    try {
      const confirmRes = await fetch(`${cleanApi}/assess_confirm/${currentTaskId}`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          ...(await getAuthHeaders(userRole)),
        },
        body: JSON.stringify({
          turns: reviewTurns.map((t) => ({
            turn_id: t.turn_id,
            role: t.role,
            transcript: t.transcript,
            deleted: Boolean(t.deleted),
          })),
        }),
      });

      const confirmJson = (await confirmRes.json().catch(() => ({}))) as {
        success?: boolean;
        rag_saved_count?: number;
        error?: string;
        detail?: string;
      };
      if (!confirmRes.ok || !confirmJson.success) {
        throw new Error(confirmJson.error || confirmJson.detail || 'Không thể xác nhận transcript để chấm điểm.');
      }

      const ragSavedInitial = Number(confirmJson.rag_saved_count || 0);
      setReviewTaskId(null);
      setReviewTurns([]);
      setOriginalReviewMap({});

      const pollOutcome = await pollAssessmentUntilPauseOrDone(currentTaskId, cleanApi, userRole);
      if (pollOutcome.kind === 'completed') {
        await finalizeScoredResult(
          pollOutcome.result,
          Math.max(ragSavedInitial, pollOutcome.ragSavedCount),
        );
      }
    } catch (err) {
      showToast(err instanceof Error ? err.message : 'Lỗi xác nhận transcript', 'danger');
    } finally {
      setConfirmingReview(false);
      setProcessing(false);
    }
  };

  const handleCancelReview = async () => {
    const taskIdToCancel = reviewTaskId;
    setReviewTaskId(null);
    setReviewTurns([]);
    setOriginalReviewMap({});
    setStepLabel('');
    if (taskIdToCancel && gpuUrl.trim()) {
      const cleanApi = gpuUrl.trim().replace(/\/+$/, '');
      const userRole = currentUser?.role || 'teacher';
      fetch(`${cleanApi}/assess_cancel/${taskIdToCancel}`, {
        method: 'POST',
        headers: await getAuthHeaders(userRole),
      }).catch(() => undefined);
    }
    showToast('Đã hủy phiên duyệt transcript.', 'info');
  };

  const handleSaveAssessment = async () => {
    if (!analysisResult || !aiEval || !selectedStudent) return;
    setSavingResult(true);

    try {
      const sourceFile = pendingAudioFileRef.current || audioFile;
      const uploadedUrl = sourceFile
        ? await uploadConversationAudio(currentUser.id, sourceFile).catch(() => '')
        : '';

      const cleanApi = gpuUrl.trim().replace(/\/+$/, '');
      const resolveAudio = async (rawUrl: string | null | undefined, suffix: string) => {
        if (!rawUrl) return rawUrl || undefined;
        if (rawUrl.startsWith('/api/media/') || rawUrl.includes('/api/media/')) return rawUrl;
        const fullUrl = rawUrl.startsWith('/audio/') && cleanApi ? `${cleanApi}${rawUrl}` : rawUrl;
        if (
          fullUrl.startsWith('/gpu/audio/') ||
          fullUrl.startsWith('/audio/') ||
          fullUrl.startsWith('http://') ||
          fullUrl.startsWith('https://')
        ) {
          return uploadAudioUrlToMedia(currentUser.id, fullUrl, suffix);
        }
        return fullUrl;
      };

      const clonedResult: AssessmentResultJson = JSON.parse(JSON.stringify(analysisResult));
      const turns = clonedResult.dialogue?.turns || clonedResult.turns || [];

      // Upload all turn audio clips concurrently (6 parallel workers instead of sequential 1-by-1)
      const audioTurnIndices = turns
        .map((t, idx) => (t.audio ? idx : -1))
        .filter((idx) => idx >= 0);
      if (audioTurnIndices.length > 0) {
        let cursor = 0;
        const concurrency = Math.min(6, audioTurnIndices.length);
        await Promise.all(
          Array.from({ length: concurrency }, async () => {
            while (cursor < audioTurnIndices.length) {
              const turnIdx = audioTurnIndices[cursor++];
              const rawAudio = turns[turnIdx]?.audio;
              if (rawAudio) {
                turns[turnIdx].audio = await resolveAudio(rawAudio, `turn_${turnIdx}`);
              }
            }
          }),
        );
      }

      clonedResult.ai_eval = aiEval;

      const sScores = clonedResult.student?.scores || {
        total: 0,
        accuracy: 0,
        fluency: 0,
        prosodic: 0,
      };

      await createAndSaveAssessment({
        teacherId: currentUser.id,
        studentId: selectedStudent.id,
        audioUrl: uploadedUrl,
        classId: selectedClassId || null,
        lessonId: selectedLessonId || null,
        title: customTitle.trim() || `Hội thoại với ${selectedStudent?.full_name || 'Học viên'}`,
        score_total: Number(sScores.total ?? aiEval.score_total ?? 0),
        score_accuracy: Number(sScores.p ?? sScores.accuracy ?? sScores.total ?? 0),
        score_fluency: Number(sScores.fc ?? sScores.fluency ?? aiEval.score_fluency_coherence ?? 0),
        score_prosodic: Number(sScores.prosodic ?? sScores.p ?? sScores.accuracy ?? 0),
        score_grammar: sScores.gra ?? aiEval.score_grammar ?? null,
        score_context: sScores.fc ?? aiEval.score_fluency_coherence ?? aiEval.score_context ?? null,
        score_lexical: sScores.lr ?? aiEval.score_lexical ?? null,
        llm_feedback: aiEval.conversation_summary || null,
        result_json: clonedResult,
      });

      pendingAudioFileRef.current = null;
      setAnalysisResult(null);
      setAiEval(null);
      handleClearAudio();
      showToast('Đã lưu kết quả chấm vào Lịch sử!', 'success');
      setSubTab('history');
      void loadHistory();
      onChanged?.();
    } catch (err) {
      showToast(err instanceof Error ? err.message : 'Lỗi lưu kết quả đánh giá', 'danger');
    } finally {
      setSavingResult(false);
    }
  };

  const handleConfirmDeleteSaved = async () => {
    if (!deletingAssessment) return;
    setDeletingBusy(true);
    try {
      await deleteAssessment(deletingAssessment.id);
      setDeletingAssessment(null);
      showToast('Đã xóa bản ghi đánh giá.', 'info');
      await loadHistory();
      onChanged?.();
    } catch (err) {
      showToast(err instanceof Error ? err.message : 'Lỗi xóa bản ghi', 'danger');
    } finally {
      setDeletingBusy(false);
    }
  };

  const activeScores = useMemo(() => {
    if (!analysisResult) return null;
    if (speakerView === 'teacher') {
      const tScores = analysisResult.teacher?.scores;
      if (tScores && (tScores.total != null || tScores.p != null || tScores.accuracy != null)) {
        return {
          total: Number(tScores.total ?? 0),
          pr: Number(tScores.p ?? tScores.accuracy ?? tScores.total ?? 0),
          fc: tScores.fc ?? null,
          lr: tScores.lr ?? null,
          gra: tScores.gra ?? null,
        };
      }
      if (analysisResult.teacher?.sentences) {
        const scored = analysisResult.teacher.sentences.filter((s) => s.scores?.total != null);
        if (scored.length === 0) return { total: 0, pr: 0, fc: null, lr: null, gra: null };
        const avg = (fn: (s: NonNullable<(typeof scored)[number]['scores']>) => number) =>
          scored.reduce((a, b) => a + fn(b.scores!), 0) / scored.length;
        return {
          total: avg((s) => s.total || 0),
          pr: avg((s) => s.p ?? s.accuracy ?? 0),
          fc: null as number | null,
          lr: null as number | null,
          gra: null as number | null,
        };
      }
      return { total: 0, pr: 0, fc: null, lr: null, gra: null };
    }

    const sScores = analysisResult.student?.scores;
    return {
      total: Number(sScores?.total ?? sScores?.overall ?? aiEval?.score_total ?? 0),
      pr: Number(sScores?.p ?? sScores?.accuracy ?? sScores?.total ?? 0),
      fc: sScores?.fc ?? sScores?.context ?? aiEval?.score_fluency_coherence ?? aiEval?.score_context ?? null,
      lr: sScores?.lr ?? sScores?.lexical ?? aiEval?.score_lexical ?? null,
      gra: sScores?.gra ?? sScores?.grammar ?? aiEval?.score_grammar ?? null,
    };
  }, [analysisResult, aiEval, speakerView]);

  const turns = useMemo(
    () => analysisResult?.dialogue?.turns || analysisResult?.turns || [],
    [analysisResult],
  );

  const reviewStats = useMemo(() => {
    let editedCount = 0;
    let roleChangedCount = 0;
    let deletedCount = 0;
    for (const t of reviewTurns) {
      if (t.deleted) {
        deletedCount += 1;
        continue;
      }
      const orig = originalReviewMap[t.turn_id];
      if (!orig) continue;
      if (orig.transcript.trim() !== t.transcript.trim()) editedCount += 1;
      if (orig.role !== t.role) roleChangedCount += 1;
    }
    return {
      total: reviewTurns.length,
      active: reviewTurns.length - deletedCount,
      editedCount,
      roleChangedCount,
      deletedCount,
    };
  }, [reviewTurns, originalReviewMap]);

  const cleanApiBase = useMemo(() => gpuUrl.trim().replace(/\/+$/, ''), [gpuUrl]);

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="ĐÁNH GIÁ HỘI THOẠI 1-1"
        title="Chấm & Đánh giá Hội thoại 1-1"
        subtitle="Tải lên bản ghi hội thoại 1-1 để AI tách giọng nói, chấm điểm chi tiết và lưu lịch sử đánh giá."
        action={
          <div className="inline-flex rounded-2xl border border-slate-200 bg-slate-100/90 p-1">
            <button
              type="button"
              onClick={() => setSubTab('new')}
              className={`inline-flex items-center gap-1.5 rounded-xl px-4 py-2 text-xs font-semibold transition ${
                subTab === 'new'
                  ? 'bg-white text-blue-700 shadow-sm'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              <Mic className="h-3.5 w-3.5" />
              Chấm mới
            </button>
            <button
              type="button"
              onClick={() => setSubTab('history')}
              className={`inline-flex items-center gap-1.5 rounded-xl px-4 py-2 text-xs font-semibold transition ${
                subTab === 'history'
                  ? 'bg-white text-blue-700 shadow-sm'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              <History className="h-3.5 w-3.5" />
              Lịch sử đã lưu ({historyData.total})
            </button>
          </div>
        }
      />

      {subTab === 'new' ? (
        <div key="tab-new" className="space-y-6">
          {!hasVoiceEnrolled(currentUser) && (
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-amber-200 bg-amber-50/90 p-4 text-xs text-amber-900">
              <div className="flex items-center gap-2.5">
                <AlertTriangle className="h-5 w-5 shrink-0 text-amber-600" />
                <span>
                  Bạn chưa đăng ký mẫu giọng nói Giáo viên nên AI chưa thể tách chính xác giọng của bạn khỏi giọng học viên.
                </span>
              </div>
              <button
                type="button"
                onClick={onNavigateProfile}
                className="rounded-xl bg-amber-500 px-3.5 py-2 font-bold text-white shadow-sm hover:bg-amber-600 transition"
              >
                Đăng ký giọng ngay
              </button>
            </div>
          )}

          {/* Setup Card */}
          <div className="section-card grid gap-5 lg:grid-cols-2">
            <div>
              <label className="mb-2 block text-xs font-semibold uppercase text-slate-600">
                1. File ghi âm hội thoại 1-1
              </label>
              <div
                onClick={() => fileInputRef.current?.click()}
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragOver(true);
                }}
                onDragLeave={() => setDragOver(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setDragOver(false);
                  handleSelectFile(e.dataTransfer.files?.[0]);
                }}
                className={`upload-dropzone ${dragOver ? 'dragover' : ''}`}
              >
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="audio/*"
                  className="hidden"
                  onChange={(e) => handleSelectFile(e.target.files?.[0])}
                />
                <CloudUpload className="mx-auto mb-2 h-9 w-9 text-blue-600" />
                <p className="text-sm font-bold text-slate-900">Kéo thả hoặc chọn tệp ghi âm</p>
                <p className="mt-1 text-xs text-slate-500">Hỗ trợ các tệp ghi âm phổ biến (dưới 300MB)</p>
              </div>

              {audioFile && audioObjectUrl && (
                <div className="mt-3 rounded-2xl border border-slate-200 bg-slate-50/85 p-3 space-y-2">
                  <div className="flex items-center justify-between gap-2 text-xs">
                    <span className="truncate font-bold text-slate-900">{audioFile.name}</span>
                    <button
                      type="button"
                      onClick={handleClearAudio}
                      className="rounded-lg border border-rose-200 bg-rose-50 p-1.5 text-rose-600 hover:bg-rose-100"
                    >
                      <Trash2 className="h-4 w-4" />
                    </button>
                  </div>
                  <audio controls src={audioObjectUrl} className="h-8 w-full" />
                </div>
              )}
            </div>

            <div className="space-y-4">
              {myClasses.length > 0 && (
                <div className="grid gap-3 sm:grid-cols-2">
                  <div>
                    <label className="mb-1.5 block text-xs font-semibold uppercase text-slate-600">
                      Lớp học (tùy chọn)
                    </label>
                    <select
                      value={selectedClassId}
                      onChange={(e) => {
                        setSelectedClassId(e.target.value);
                        setSelectedLessonId('');
                        setSelectedStudentId('');
                      }}
                      className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-sm text-slate-900 focus:border-blue-600 focus:outline-none"
                    >
                      <option value="">-- Không gắn lớp (Chấm lẻ) --</option>
                      {myClasses.map((c) => (
                        <option key={c.id} value={c.id}>
                          {c.name} ({c.code})
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label className="mb-1.5 block text-xs font-semibold uppercase text-slate-600">
                      Buổi học (tùy chọn)
                    </label>
                    <select
                      value={selectedLessonId}
                      onChange={(e) => setSelectedLessonId(e.target.value)}
                      disabled={!selectedClassId || classLessons.length === 0}
                      className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-sm text-slate-900 focus:border-blue-600 focus:outline-none disabled:bg-slate-50 disabled:text-slate-400"
                    >
                      <option value="">
                        {!selectedClassId
                          ? '-- Chọn lớp trước --'
                          : classLessons.length === 0
                            ? '-- Lớp chưa có buổi học --'
                            : '-- Không gắn buổi cụ thể --'}
                      </option>
                      {classLessons.map((l) => (
                        <option key={l.id} value={l.id}>
                          Buổi {l.lesson_no}: {l.title}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>
              )}

              <div>
                <label className="mb-2 block text-xs font-semibold uppercase text-slate-600">
                  2. Chọn Học viên {selectedClassId ? 'của lớp' : 'phụ trách'}
                </label>
                <select
                  value={selectedStudentId}
                  onChange={(e) => {
                    const nextStudentId = e.target.value;
                    setSelectedStudentId(nextStudentId);
                    if (!selectedClassId && nextStudentId) {
                      const matchedClasses = studentActiveClassMap[nextStudentId] || [];
                      if (matchedClasses.length === 1) {
                        setSelectedClassId(matchedClasses[0]);
                        setSelectedLessonId('');
                      }
                    }
                  }}
                  className="w-full rounded-lg border border-slate-200 bg-white px-3.5 py-2.5 text-sm text-slate-900 focus:border-blue-600 focus:outline-none"
                >
                  <option value="">
                    {visibleStudents.length === 0
                      ? '-- Chưa có học viên nào trong phạm vi chọn --'
                      : '-- Chọn học viên --'}
                  </option>
                  {visibleStudents.map((s) => {
                    const ready = Boolean(parseVoiceEmbeddings(s));
                    return (
                      <option key={s.id} value={s.id}>
                        {s.full_name} {ready ? '(Đã có giọng)' : '(Chưa có giọng)'}
                      </option>
                    );
                  })}
                </select>
                {selectedStudent && !studentEmb && (
                  <p className="mt-1.5 text-xs font-medium text-amber-700">
                    Học viên này chưa đăng ký mẫu giọng nói trong Hồ sơ.
                  </p>
                )}
              </div>

              <label className="flex cursor-pointer items-center gap-2.5 rounded-xl border border-slate-200 bg-slate-50/80 p-3.5 text-xs font-medium text-slate-700">
                <input
                  type="checkbox"
                  checked={scoreTeacher}
                  onChange={(e) => setScoreTeacher(e.target.checked)}
                  className="h-4 w-4 rounded accent-blue-600"
                />
                <span>Chấm thêm điểm phát âm cho lượt nói của Giáo viên (tùy chọn)</span>
              </label>

              <label className="flex cursor-pointer items-center gap-2.5 rounded-xl border border-blue-200 bg-blue-50/60 p-3.5 text-xs font-medium text-slate-700">
                <input
                  type="checkbox"
                  checked={requireReview}
                  onChange={(e) => setRequireReview(e.target.checked)}
                  className="h-4 w-4 rounded accent-blue-600"
                />
                <span>
                  Duyệt &amp; sửa transcript trước khi chấm điểm (lượt đã sửa sẽ được lưu vào Qdrant RAG)
                </span>
              </label>

              <button
                type="button"
                disabled={processing || confirmingReview || !audioFile || !teacherEmb || !studentEmb}
                onClick={handleRunAssessment}
                className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-slate-900 px-5 py-3 text-sm font-semibold text-white hover:bg-slate-800 disabled:cursor-not-allowed disabled:opacity-45 transition-colors duration-150"
              >
                {processing ? (
                  <>
                    <Loader2 className="size-4 animate-spin" />
                    Đang xử lý...
                  </>
                ) : (
                  <>
                    <Mic className="size-4" />
                    Bắt đầu Tách giọng &amp; Chấm điểm
                  </>
                )}
              </button>
            </div>
          </div>

          {processing && (
            <div className="section-card flex items-center gap-3 border-blue-200 bg-blue-50/75">
              <Loader2 className="h-5 w-5 animate-spin text-blue-600" />
              <div className="text-sm font-medium text-slate-800">{stepLabel}</div>
            </div>
          )}

          {reviewTaskId && reviewTurns.length > 0 && !processing && (
            <div className="section-card space-y-4 border-2 border-blue-200 bg-white">
              <div className="flex flex-wrap items-start justify-between gap-3 border-b border-slate-100 pb-3">
                <div className="space-y-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <Database className="h-5 w-5 text-blue-600" />
                    <h3 className="text-base font-bold text-slate-900">
                      Duyệt &amp; Chỉnh sửa Transcript trước khi chấm điểm
                    </h3>
                    <span className="rounded-full border border-blue-200 bg-blue-50 px-2.5 py-0.5 text-xs font-semibold text-blue-700">
                      {reviewStats.active}/{reviewStats.total} lượt hợp lệ
                    </span>
                    {reviewStats.editedCount > 0 && (
                      <span className="rounded-full border border-emerald-200 bg-emerald-50 px-2.5 py-0.5 text-xs font-semibold text-emerald-700">
                        {reviewStats.editedCount} lượt đã sửa (sẽ lưu Qdrant RAG)
                      </span>
                    )}
                    {reviewStats.deletedCount > 0 && (
                      <span className="rounded-full border border-rose-200 bg-rose-50 px-2.5 py-0.5 text-xs font-semibold text-rose-700">
                        Đã ẩn {reviewStats.deletedCount} lượt
                      </span>
                    )}
                  </div>
                  <p className="text-xs text-slate-500">
                    Nghe lại từng đoạn âm thanh, chỉnh sửa nội dung sai sót, đổi vai Giáo viên/Học viên hoặc xóa lượt nhiễu. Các đoạn được sửa nội dung sẽ tự động nạp vào bộ nhớ Vector Qdrant để cải thiện các lần nhận diện sau.
                  </p>
                </div>
              </div>

              <div className="max-h-[540px] space-y-3 overflow-y-auto pr-1">
                {reviewTurns.map((turn, idx) => {
                  const isTeacher = turn.role === 'teacher';
                  const orig = originalReviewMap[turn.turn_id];
                  const textModified = Boolean(orig && orig.transcript.trim() !== turn.transcript.trim());
                  const roleModified = Boolean(orig && orig.role !== turn.role);
                  const isModified = textModified || roleModified || Boolean(turn.deleted);
                  const audioSrc = resolvePlayableAudioUrl(turn.audio, cleanApiBase);

                  return (
                    <div
                      key={turn.turn_id}
                      className={`rounded-2xl border p-3.5 transition ${
                        turn.deleted
                          ? 'border-slate-200 bg-slate-100/70 opacity-60'
                          : isTeacher
                            ? 'border-blue-200 bg-blue-50/40'
                            : 'border-sky-200 bg-white'
                      }`}
                    >
                      <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="text-xs font-bold text-slate-400">#{idx + 1}</span>
                          <button
                            type="button"
                            disabled={Boolean(turn.deleted)}
                            onClick={() =>
                              handleUpdateReviewTurn(turn.turn_id, {
                                role: isTeacher ? 'student' : 'teacher',
                              })
                            }
                            title="Bấm để đổi vai Giáo viên / Học viên"
                            className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-xs font-bold transition disabled:cursor-not-allowed ${
                              isTeacher
                                ? 'border-blue-300 bg-blue-100 text-blue-800 hover:bg-blue-200/70'
                                : 'border-emerald-300 bg-emerald-100 text-emerald-800 hover:bg-emerald-200/70'
                            }`}
                          >
                            <ArrowLeftRight className="h-3 w-3" />
                            {isTeacher ? 'Giáo viên (T)' : 'Học viên (S)'}
                          </button>

                          <span className="rounded-md bg-slate-100 px-2 py-0.5 font-mono text-[11px] text-slate-600">
                            {formatTimeSec(turn.start_sec)} – {formatTimeSec(turn.end_sec)}
                          </span>

                          {textModified && !turn.deleted && (
                            <span className="rounded-md border border-emerald-200 bg-emerald-50 px-2 py-0.5 text-[11px] font-semibold text-emerald-700">
                              Đã sửa · RAG
                            </span>
                          )}
                          {roleModified && !turn.deleted && (
                            <span className="rounded-md border border-amber-200 bg-amber-50 px-2 py-0.5 text-[11px] font-semibold text-amber-700">
                              Đổi vai
                            </span>
                          )}
                        </div>

                        <div className="flex items-center gap-2">
                          {isModified && (
                            <button
                              type="button"
                              onClick={() => handleResetReviewTurn(turn.turn_id)}
                              className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-[11px] font-semibold text-slate-600 hover:bg-slate-50"
                            >
                              <RotateCcw className="h-3 w-3" />
                              Hoàn tác
                            </button>
                          )}
                          <button
                            type="button"
                            onClick={() =>
                              handleUpdateReviewTurn(turn.turn_id, { deleted: !turn.deleted })
                            }
                            className={`inline-flex items-center gap-1 rounded-lg border px-2.5 py-1 text-[11px] font-semibold transition ${
                              turn.deleted
                                ? 'border-blue-200 bg-blue-50 text-blue-700 hover:bg-blue-100'
                                : 'border-rose-200 bg-rose-50 text-rose-600 hover:bg-rose-100'
                            }`}
                          >
                            {turn.deleted ? (
                              <>
                                <RotateCcw className="h-3 w-3" />
                                Khôi phục
                              </>
                            ) : (
                              <>
                                <Trash2 className="h-3 w-3" />
                                Xóa lượt
                              </>
                            )}
                          </button>
                        </div>
                      </div>

                      {audioSrc && (
                        <audio controls preload="none" src={audioSrc} className="mb-2.5 h-8 w-full" />
                      )}

                      <textarea
                        rows={2}
                        disabled={Boolean(turn.deleted)}
                        value={turn.transcript}
                        onChange={(e) =>
                          handleUpdateReviewTurn(turn.turn_id, { transcript: e.target.value })
                        }
                        placeholder="Nhập nội dung transcript..."
                        className="w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-sm text-slate-900 focus:border-blue-500 focus:outline-none disabled:bg-slate-100 disabled:text-slate-400"
                      />
                    </div>
                  );
                })}
              </div>

              <div className="flex flex-wrap items-center justify-end gap-3 border-t border-slate-100 pt-3">
                <button
                  type="button"
                  disabled={confirmingReview}
                  onClick={handleCancelReview}
                  className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-4 py-2.5 text-xs font-semibold text-slate-700 hover:bg-slate-50 disabled:opacity-50"
                >
                  <X className="h-4 w-4" />
                  Hủy
                </button>
                <button
                  type="button"
                  disabled={confirmingReview || reviewStats.active === 0}
                  onClick={handleConfirmReview}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-blue-600 px-5 py-2.5 text-xs font-bold text-white shadow-sm hover:bg-blue-500 disabled:cursor-not-allowed disabled:opacity-50"
                >
                  {confirmingReview ? (
                    <Loader2 className="h-4 w-4 animate-spin" />
                  ) : (
                    <Check className="h-4 w-4" />
                  )}
                  Xác nhận &amp; Chấm điểm
                </button>
              </div>
            </div>
          )}

          {analysisResult && activeScores && (
            <div className="space-y-6">
              <div className="section-card space-y-5">
                <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-3">
                  <div className="flex items-center gap-2">
                    <BarChart3 className="h-5 w-5 text-blue-600" />
                    <h3 className="text-base font-bold text-slate-900">
                      Kết quả Đánh giá Hội thoại 1-1
                    </h3>
                    <span
                      className={`rounded-full border px-2.5 py-0.5 text-xs font-semibold ${
                        getIeltsBandLabel(activeScores.total).badgeClass
                      }`}
                    >
                      {getIeltsBandLabel(activeScores.total).band}
                    </span>
                  </div>

                  {scoreTeacher && (
                    <div className="inline-flex rounded-xl border border-slate-200 bg-slate-100 p-1 text-xs">
                      <button
                        type="button"
                        onClick={() => setSpeakerView('student')}
                        className={`rounded-lg px-3 py-1 font-semibold transition ${
                          speakerView === 'student'
                            ? 'bg-white text-sky-700 shadow-sm'
                            : 'text-slate-600'
                        }`}
                      >
                        Học viên
                      </button>
                      <button
                        type="button"
                        onClick={() => setSpeakerView('teacher')}
                        className={`rounded-lg px-3 py-1 font-semibold transition ${
                          speakerView === 'teacher'
                            ? 'bg-white text-blue-700 shadow-sm'
                            : 'text-slate-600'
                        }`}
                      >
                        Giáo viên
                      </button>
                    </div>
                  )}
                </div>

                <div className="grid items-center gap-6 lg:grid-cols-12">
                  <div className="lg:col-span-3 flex flex-col items-center justify-center rounded-xl border border-slate-200 bg-slate-50 p-5">
                    <ScoreRingGauge
                      score={activeScores.total}
                      max={9}
                      size={168}
                      strokeWidth={14}
                      label="IELTS Band / 9.0"
                    />
                  </div>

                  <div className="lg:col-span-5 flex items-center justify-center py-1">
                    <SkillRadarChart
                      size={260}
                      skills={[
                        { label: 'Pronunciation (P)', value: activeScores.pr },
                        { label: 'Fluency (FC)', value: activeScores.fc },
                        { label: 'Lexical (LR)', value: activeScores.lr },
                        { label: 'Grammar (GRA)', value: activeScores.gra },
                      ]}
                    />
                  </div>

                  <div className="lg:col-span-4">
                    <IeltsCriteriaList
                      pr={activeScores.pr}
                      fc={activeScores.fc}
                      lr={activeScores.lr}
                      gra={activeScores.gra}
                    />
                  </div>
                </div>

                {/* Save controls */}
                <div className="flex flex-wrap items-center gap-3 rounded-2xl border border-emerald-200 bg-emerald-50/80 p-3.5">
                  <input
                    type="text"
                    value={customTitle}
                    onChange={(e) => setCustomTitle(e.target.value)}
                    placeholder="Tiêu đề lưu trữ..."
                    className="flex-1 min-w-[220px] rounded-xl border border-slate-200 bg-white px-3.5 py-2 text-sm text-slate-900 focus:border-emerald-500 focus:outline-none"
                  />
                  <button
                    type="button"
                    disabled={savingResult}
                    onClick={handleSaveAssessment}
                    className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-600 px-4 py-2 text-xs font-bold text-white shadow-sm hover:bg-emerald-500 disabled:opacity-50"
                  >
                    {savingResult ? (
                      <Loader2 className="h-4 w-4 animate-spin" />
                    ) : (
                      <Save className="h-4 w-4" />
                    )}
                    Lưu vào Lịch sử
                  </button>
                  <button
                    type="button"
                    disabled={savingResult}
                    onClick={handleDiscardResult}
                    className="rounded-xl border border-slate-200 bg-white px-3.5 py-2 text-xs font-semibold text-slate-600 hover:bg-slate-50"
                  >
                    Hủy kết quả
                  </button>
                </div>
              </div>

              {aiEval && (
                <div className="section-card">
                  <ComprehensiveAiFeedback
                    aiEval={aiEval}
                    otf={analysisResult.overall_transformer_feedback}
                    scores={{
                      total: activeScores.total,
                      accuracy: activeScores.pr,
                      context: activeScores.fc,
                      lexical: activeScores.lr,
                      grammar: activeScores.gra,
                    }}
                  />
                </div>
              )}

              <div className="section-card">
                <h4 className="mb-4 text-sm font-bold text-slate-900">
                  Chi tiết từng lượt hội thoại ({turns.length})
                </h4>
                <DialogueTimeline turns={turns} />
              </div>
            </div>
          )}
        </div>
      ) : (
        /* TAB 2: HISTORY */
        <div key="tab-history" className="space-y-4">
          <div className="section-card flex flex-wrap items-center justify-between gap-3">
            <div className="relative flex-1 min-w-[240px]">
              <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400" />
              <input
                type="text"
                value={historySearch}
                onChange={(e) => setHistorySearch(e.target.value)}
                placeholder="Tìm theo tên học viên hoặc tiêu đề buổi chấm..."
                className="w-full rounded-xl border border-slate-200 bg-slate-50/80 py-2.5 pl-9 pr-3 text-sm text-slate-900 placeholder-slate-400 focus:border-blue-500 focus:bg-white focus:outline-none"
              />
            </div>
            <span className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-500">
              <CheckCircle2 className="h-4 w-4 text-emerald-600" />
              Tổng số: {historyData.total} bản ghi
            </span>
          </div>

          {loadingHistory && historyData.items.length === 0 ? (
            <div className="flex justify-center py-12">
              <Loader2 className="h-7 w-7 animate-spin text-blue-600" />
            </div>
          ) : historyData.items.length === 0 ? (
            <div className="section-card py-12 text-center text-sm text-slate-500">
              Chưa có kết quả chấm hội thoại 1-1 nào được lưu.
            </div>
          ) : (
            <>
              <div className={`grid gap-3 lg:grid-cols-2 ${loadingHistory ? 'opacity-60' : ''}`}>
                {historyData.items.map((item) => (
                  <AssessmentCard
                    key={item.id}
                    assessment={item}
                    showDelete
                    onSelect={setDetailAssessment}
                    onDelete={setDeletingAssessment}
                  />
                ))}
              </div>
              <Pagination
                page={historyPage}
                pageSize={HISTORY_PAGE_SIZE}
                totalCount={historyData.total}
                onPageChange={setHistoryPage}
                disabled={loadingHistory}
                itemLabel="buổi chấm"
              />
            </>
          )}
        </div>
      )}

      {/* MODAL: Delete Saved Assessment Confirm */}
      <Modal
        open={Boolean(deletingAssessment)}
        onClose={() => setDeletingAssessment(null)}
        maxWidthClass="max-w-md"
        title="Xác nhận xóa đánh giá 1-1"
      >
        <div className="space-y-4 text-sm text-slate-600">
          <p>
            Bạn có chắc chắn muốn xóa bản ghi{' '}
            <strong className="text-slate-900">
              {deletingAssessment?.result_json?.title || 'Chấm hội thoại 1-1'}
            </strong>
            ? Hành động này không thể hoàn tác.
          </p>
          <div className="flex justify-end gap-2">
            <button
              type="button"
              onClick={() => setDeletingAssessment(null)}
              className="rounded-xl border border-slate-200 bg-white px-4 py-2 text-xs font-semibold text-slate-700"
            >
              Hủy
            </button>
            <button
              type="button"
              disabled={deletingBusy}
              onClick={handleConfirmDeleteSaved}
              className="inline-flex items-center gap-1.5 rounded-xl bg-rose-600 px-4 py-2 text-xs font-semibold text-white hover:bg-rose-500 disabled:opacity-50"
            >
              {deletingBusy && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
              Xác nhận xóa
            </button>
          </div>
        </div>
      </Modal>

      <AssessmentDetailModal
        assessment={detailAssessment}
        onClose={() => setDetailAssessment(null)}
      />
    </div>
  );
}
