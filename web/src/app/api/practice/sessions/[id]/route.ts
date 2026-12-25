import { jsonResponse, requireActiveUser } from '@/lib/server/auth';
import { dbQuery, dbQueryOne, formatPgError, withBypassTransaction } from '@/lib/server/db';
import { isClassTeacher, isTeacherOf, isUuid } from '@/lib/server/rbac';

export const runtime = 'nodejs';

async function canAccessSession(
  user: { id: string; role: string },
  session: { student_id: string; set_id: string; class_id: string | null },
): Promise<boolean> {
  if (user.role === 'admin') return true;
  if (session.student_id === user.id) return true;
  if (user.role !== 'teacher') return false;
  if (session.class_id && (await isClassTeacher(user.id, session.class_id))) return true;
  if (await isTeacherOf(user.id, session.student_id)) return true;
  const setOwner = await dbQueryOne<{ ok: boolean }>(
    'SELECT EXISTS (SELECT 1 FROM public.question_sets WHERE id = $1 AND teacher_id = $2) AS ok',
    [session.set_id, user.id],
  );
  return Boolean(setOwner?.ok);
}

export async function GET(
  req: Request,
  context: { params: Promise<{ id: string }> },
): Promise<Response> {
  const auth = await requireActiveUser(req);
  if (!auth.ok) return auth.response;

  const { id: sessionId } = await context.params;
  if (!isUuid(sessionId)) return jsonResponse(400, { error: 'ID phiên làm bài không hợp lệ.' });

  const session = await dbQueryOne<{
    id: string;
    student_id: string;
    set_id: string;
    mode: string;
    status: string;
    assignment_id: string | null;
    class_id: string | null;
    is_late: boolean;
    score_total: number | null;
    score_accuracy: number | null;
    score_fluency: number | null;
    score_prosodic: number | null;
    score_grammar: number | null;
    score_context: number | null;
    score_lexical: number | null;
    exam_band: string | null;
    teacher_comment: string | null;
    reviewed_by: string | null;
    reviewed_at: string | null;
    started_at: string;
    completed_at: string | null;
  }>(
    `SELECT ps.id, ps.student_id, ps.set_id, ps.mode, ps.status, ps.assignment_id,
            ps.class_id, ps.is_late, ps.score_total, ps.score_accuracy, ps.score_fluency,
            ps.score_prosodic, ps.score_grammar, ps.score_context, ps.score_lexical,
            ps.exam_band, ps.teacher_comment, ps.reviewed_by, ps.reviewed_at,
            ps.started_at, ps.completed_at,
            json_build_object(
              'id', qs.id,
              'title', qs.title,
              'level', qs.level,
              'exam_type', qs.exam_type,
              'description', qs.description
            ) AS question_set
     FROM public.practice_sessions ps
     LEFT JOIN public.question_sets qs ON qs.id = ps.set_id
     WHERE ps.id = $1
     LIMIT 1`,
    [sessionId],
  );

  if (!session) return jsonResponse(404, { error: 'Không tìm thấy phiên làm bài.' });
  if (!(await canAccessSession(auth.user, session))) {
    return jsonResponse(403, { error: 'Bạn không có quyền xem phiên làm bài này.' });
  }

  const answersRes = await dbQuery(
    `SELECT pa.id, pa.question_id, pa.audio_url, pa.transcript, pa.score_total,
            pa.score_accuracy, pa.score_fluency, pa.score_prosodic,
            pa.score_grammar, pa.score_context, pa.score_lexical,
            pa.result_json, pa.created_at,
            json_build_object(
              'id', q.id,
              'order_num', q.order_num,
              'part_title', q.part_title,
              'question_text', q.question_text,
              'task_type', q.task_type,
              'prep_time', q.prep_time,
              'response_time', q.response_time
            ) AS question
     FROM public.practice_answers pa
     LEFT JOIN public.questions q ON q.id = pa.question_id
     WHERE pa.session_id = $1
     ORDER BY pa.created_at ASC`,
    [sessionId],
  );

  return jsonResponse(200, { ...session, answers: answersRes.rows });
}

export async function POST(
  req: Request,
  context: { params: Promise<{ id: string }> },
): Promise<Response> {
  const auth = await requireActiveUser(req);
  if (!auth.ok) return auth.response;

  const { id: sessionId } = await context.params;
  if (!isUuid(sessionId)) return jsonResponse(400, { error: 'ID phiên làm bài không hợp lệ.' });

  let body: Record<string, unknown>;
  try {
    body = (await req.json()) as Record<string, unknown>;
  } catch {
    return jsonResponse(400, { error: 'Dữ liệu không hợp lệ.' });
  }

  const action = String(body.action || '');
  const session = await dbQueryOne<{
    id: string;
    student_id: string;
    set_id: string;
    class_id: string | null;
    status: string;
  }>('SELECT id, student_id, set_id, class_id, status FROM public.practice_sessions WHERE id = $1 LIMIT 1', [
    sessionId,
  ]);
  if (!session) return jsonResponse(404, { error: 'Không tìm thấy phiên làm bài.' });

  if (action === 'save_answer') {
    if (session.student_id !== auth.user.id && auth.user.role !== 'admin') {
      return jsonResponse(403, { error: 'Không có quyền lưu câu trả lời vào phiên này.' });
    }
    if (session.status !== 'in_progress') {
      return jsonResponse(400, { error: 'Phiên làm bài đã hoàn tất, không thể sửa đổi.' });
    }
    const questionId = String(body.question_id || '').trim();
    if (!isUuid(questionId)) return jsonResponse(400, { error: 'ID câu hỏi không hợp lệ.' });

    const saved = await dbQueryOne(
      `INSERT INTO public.practice_answers (
         session_id, question_id, audio_url, transcript, score_total,
         score_accuracy, score_fluency, score_prosodic,
         score_grammar, score_context, score_lexical, result_json
       )
       VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12::jsonb)
       ON CONFLICT (session_id, question_id) DO UPDATE
         SET audio_url = EXCLUDED.audio_url,
             transcript = EXCLUDED.transcript,
             score_total = EXCLUDED.score_total,
             score_accuracy = EXCLUDED.score_accuracy,
             score_fluency = EXCLUDED.score_fluency,
             score_prosodic = EXCLUDED.score_prosodic,
             score_grammar = EXCLUDED.score_grammar,
             score_context = EXCLUDED.score_context,
             score_lexical = EXCLUDED.score_lexical,
             result_json = EXCLUDED.result_json,
             created_at = timezone('utc'::text, now())
       RETURNING *`,
      [
        sessionId,
        questionId,
        body.audio_url ?? null,
        String(body.transcript || ''),
        Number(body.score_total ?? 0),
        Number(body.score_accuracy ?? 0),
        Number(body.score_fluency ?? 0),
        Number(body.score_prosodic ?? 0),
        body.score_grammar ?? null,
        body.score_context ?? null,
        body.score_lexical ?? null,
        body.result_json ? JSON.stringify(body.result_json) : null,
      ],
    );
    return jsonResponse(200, saved);
  }

  if (action === 'complete') {
    if (session.student_id !== auth.user.id && auth.user.role !== 'admin') {
      return jsonResponse(403, { error: 'Không có quyền hoàn tất phiên này.' });
    }

    const ansRes = await dbQuery<{
      score_total: number | null;
      score_accuracy: number | null;
      score_fluency: number | null;
      score_prosodic: number | null;
      score_grammar: number | null;
      score_context: number | null;
      score_lexical: number | null;
    }>(
      `SELECT score_total, score_accuracy, score_fluency, score_prosodic,
              score_grammar, score_context, score_lexical
       FROM public.practice_answers WHERE session_id = $1`,
      [sessionId],
    );

    const list = ansRes.rows;
    const validCount = list.filter((a) => a.score_total != null).length;

    let avgTotal = 0;
    let avgAcc = 0;
    let avgFlu = 0;
    let avgPro = 0;
    let avgGrammar = 0;
    let avgContext = 0;
    let avgLexical = 0;
    let countGrammar = 0;
    let countContext = 0;
    let countLexical = 0;

    if (validCount > 0) {
      for (const a of list) {
        avgTotal += Number(a.score_total || 0);
        avgAcc += Number(a.score_accuracy || 0);
        avgFlu += Number(a.score_fluency || 0);
        avgPro += Number(a.score_prosodic || 0);
        if (a.score_grammar != null) {
          avgGrammar += Number(a.score_grammar);
          countGrammar++;
        }
        if (a.score_context != null) {
          avgContext += Number(a.score_context);
          countContext++;
        }
        if (a.score_lexical != null) {
          avgLexical += Number(a.score_lexical);
          countLexical++;
        }
      }
      avgTotal /= validCount;
      avgAcc /= validCount;
      avgFlu /= validCount;
      avgPro /= validCount;
      avgGrammar = countGrammar > 0 ? avgGrammar / countGrammar : 0;
      avgContext = countContext > 0 ? avgContext / countContext : 0;
      avgLexical = countLexical > 0 ? avgLexical / countLexical : 0;
    }

    const examBand = typeof body.exam_band === 'string' && body.exam_band.trim() ? body.exam_band.trim() : null;

    try {
      await dbQuery(
        `UPDATE public.practice_sessions
         SET status = 'completed',
             score_total = $2,
             score_accuracy = $3,
             score_fluency = $4,
             score_prosodic = $5,
             score_grammar = $6,
             score_context = $7,
             score_lexical = $8,
             exam_band = COALESCE($9, exam_band),
             completed_at = timezone('utc'::text, now())
         WHERE id = $1`,
        [
          sessionId,
          avgTotal,
          avgAcc,
          avgFlu,
          avgPro,
          avgGrammar > 0 ? avgGrammar : null,
          avgContext > 0 ? avgContext : null,
          avgLexical > 0 ? avgLexical : null,
          examBand,
        ],
      );
      return jsonResponse(200, {
        score_total: avgTotal,
        score_accuracy: avgAcc,
        score_fluency: avgFlu,
        score_prosodic: avgPro,
        score_grammar: avgGrammar > 0 ? avgGrammar : null,
        score_context: avgContext > 0 ? avgContext : null,
        score_lexical: avgLexical > 0 ? avgLexical : null,
        exam_band: examBand,
      });
    } catch (err) {
      return jsonResponse(400, { error: formatPgError(err) });
    }
  }

  if (action === 'review') {
    if (!['teacher', 'admin'].includes(auth.user.role)) {
      return jsonResponse(403, { error: 'Chỉ Giáo viên hoặc Quản trị viên mới được duyệt bài.' });
    }
    if (!['completed', 'reviewed'].includes(session.status)) {
      return jsonResponse(400, { error: 'Học viên chưa hoàn thành phiên làm bài này.' });
    }
    if (!(await canAccessSession(auth.user, session))) {
      return jsonResponse(403, { error: 'Bạn không có quyền nhận xét bài làm của học viên lớp khác.' });
    }

    const commentText = typeof body.comment === 'string' ? body.comment.trim() || null : null;
    const updated = await withBypassTransaction(async (client) => {
      const res = await client.query(
        `UPDATE public.practice_sessions
         SET status = 'reviewed',
             teacher_comment = $2,
             reviewed_by = $3,
             reviewed_at = timezone('utc'::text, now())
         WHERE id = $1
         RETURNING id, status, teacher_comment, reviewed_by, reviewed_at`,
        [sessionId, commentText, auth.user.id],
      );
      return res.rows[0];
    });
    return jsonResponse(200, updated);
  }

  return jsonResponse(400, { error: 'Hành động không hợp lệ.' });
}

export async function DELETE(
  req: Request,
  context: { params: Promise<{ id: string }> },
): Promise<Response> {
  const auth = await requireActiveUser(req);
  if (!auth.ok) return auth.response;

  const { id: sessionId } = await context.params;
  if (!isUuid(sessionId)) return jsonResponse(400, { error: 'ID phiên làm bài không hợp lệ.' });

  const session = await dbQueryOne<{ student_id: string; status: string }>(
    'SELECT student_id, status FROM public.practice_sessions WHERE id = $1 LIMIT 1',
    [sessionId],
  );
  if (!session) return jsonResponse(200, { success: true });

  if (auth.user.role !== 'admin') {
    if (session.student_id !== auth.user.id || session.status !== 'in_progress') {
      return jsonResponse(403, { error: 'Chỉ được hủy phiên làm bài nháp của chính bạn.' });
    }
  }

  await withBypassTransaction((client) => client.query('DELETE FROM public.practice_sessions WHERE id = $1', [sessionId]));
  return jsonResponse(200, { success: true });
}
