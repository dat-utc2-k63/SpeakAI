import { jsonResponse, requireActiveUser } from '@/lib/server/auth';
import { dbQuery, dbQueryOne } from '@/lib/server/db';

export const runtime = 'nodejs';

interface AsrTurnRow {
  id: string;
  assessment_id: string;
  assessment_title: string | null;
  turn_index: number;
  teacher_id: string | null;
  teacher_name: string | null;
  student_name: string | null;
  role: 'student' | 'teacher';
  teacher_prompt: string | null;
  asr_before: string;
  human_after: string;
  audio_url: string;
  full_audio_url: string | null;
  duration_sec: number;
  was_edited: boolean;
  transcript_reviewed: boolean;
  created_at: string;
}

const VALID_DATE_RE = /^\d{4}-\d{2}-\d{2}$/;

const TURNS_CTE = `
  WITH turns AS (
    SELECT
      (a.id::text || '#' || turn_ord::text) AS id,
      a.id::text AS assessment_id,
      coalesce(nullif(trim(a.result_json->>'title'), ''), 'Hội thoại 1-1') AS assessment_title,
      turn_ord::int AS turn_index,
      a.teacher_id::text AS teacher_id,
      tc.full_name AS teacher_name,
      st.full_name AS student_name,
      CASE
        WHEN lower(coalesce(turn->>'role', 'student')) IN ('t', 'teacher', 'interviewer', 'examiner')
        THEN 'teacher'
        ELSE 'student'
      END AS role,
      nullif(trim(coalesce(turn->>'teacher_prompt', '')), '') AS teacher_prompt,
      coalesce(nullif(trim(turn->>'asr_before'), ''), trim(turn->>'transcript')) AS asr_before,
      trim(turn->>'transcript') AS human_after,
      trim(turn->>'audio') AS audio_url,
      nullif(trim(coalesce(a.audio_url, '')), '') AS full_audio_url,
      CASE
        WHEN coalesce(turn->>'duration_sec', '') ~ '^[0-9]+(\\.[0-9]+)?$'
        THEN (turn->>'duration_sec')::double precision
        ELSE 0
      END AS duration_sec,
      coalesce((turn->>'was_edited')::boolean, false) AS was_edited,
      coalesce((a.result_json->>'transcript_reviewed')::boolean, false) AS transcript_reviewed,
      a.created_at
    FROM public.assessments a
    CROSS JOIN LATERAL jsonb_array_elements(
      coalesce(a.result_json->'dialogue'->'turns', '[]'::jsonb)
    ) WITH ORDINALITY AS t(turn, turn_ord)
    LEFT JOIN public.profiles st ON st.id = a.student_id
    LEFT JOIN public.profiles tc ON tc.id = a.teacher_id
    WHERE a.saved = true
      AND coalesce(trim(turn->>'transcript'), '') <> ''
      AND coalesce(trim(turn->>'audio'), '') LIKE '/api/media/%'
  )
`;

export async function GET(req: Request): Promise<Response> {
  const auth = await requireActiveUser(req, { roles: ['admin'] });
  if (!auth.ok) return auth.response;

  const { searchParams } = new URL(req.url);
  const page = Math.max(1, Number.parseInt(searchParams.get('page') || '1', 10) || 1);
  const pageSize = Math.min(50, Math.max(1, Number.parseInt(searchParams.get('pageSize') || '15', 10) || 15));
  const role = (searchParams.get('role') || '').trim().toLowerCase();
  const reviewedOnly = searchParams.get('reviewedOnly') === 'true';
  const edited = (searchParams.get('edited') || '').trim().toLowerCase();
  const fromDate = (searchParams.get('fromDate') || '').trim();
  const toDate = (searchParams.get('toDate') || '').trim();
  const search = (searchParams.get('search') || '').trim();

  const whereClauses: string[] = [];
  const params: unknown[] = [];

  if (role === 'student' || role === 'teacher') {
    params.push(role);
    whereClauses.push(`role = $${params.length}`);
  }
  if (reviewedOnly) {
    whereClauses.push('transcript_reviewed = true');
  }
  if (edited === 'true' || edited === 'false') {
    params.push(edited === 'true');
    whereClauses.push(`was_edited = $${params.length}`);
  }
  if (fromDate && VALID_DATE_RE.test(fromDate)) {
    params.push(fromDate);
    whereClauses.push(`created_at >= $${params.length}::date`);
  }
  if (toDate && VALID_DATE_RE.test(toDate)) {
    params.push(toDate);
    whereClauses.push(`created_at < ($${params.length}::date + interval '1 day')`);
  }
  if (search) {
    params.push(`%${search}%`);
    const p = `$${params.length}`;
    whereClauses.push(
      `(human_after ILIKE ${p} OR asr_before ILIKE ${p} OR coalesce(student_name, '') ILIKE ${p} OR coalesce(teacher_prompt, '') ILIKE ${p} OR coalesce(assessment_title, '') ILIKE ${p})`,
    );
  }

  const whereSql = whereClauses.length ? `WHERE ${whereClauses.join(' AND ')}` : '';
  const offset = (page - 1) * pageSize;

  const [statsRow, countRow, listRes] = await Promise.all([
    dbQueryOne<{
      total_samples: string;
      reviewed_samples: string;
      edited_count: string;
      unchanged_count: string;
      student_count: string;
      teacher_count: string;
      assessment_count: string;
      total_duration_sec: string;
    }>(`${TURNS_CTE}
        SELECT
          count(*)::text AS total_samples,
          count(*) FILTER (WHERE transcript_reviewed = true)::text AS reviewed_samples,
          count(*) FILTER (WHERE was_edited = true)::text AS edited_count,
          count(*) FILTER (WHERE was_edited = false)::text AS unchanged_count,
          count(*) FILTER (WHERE role = 'student')::text AS student_count,
          count(*) FILTER (WHERE role = 'teacher')::text AS teacher_count,
          count(distinct assessment_id)::text AS assessment_count,
          coalesce(sum(duration_sec), 0)::text AS total_duration_sec
        FROM turns`),
    dbQueryOne<{ cnt: string }>(
      `${TURNS_CTE} SELECT count(*)::text AS cnt FROM turns ${whereSql}`,
      params,
    ),
    dbQuery<AsrTurnRow>(
      `${TURNS_CTE}
       SELECT
         id, assessment_id, assessment_title, turn_index,
         teacher_id, teacher_name, student_name, role,
         teacher_prompt, asr_before, human_after,
         audio_url, full_audio_url, duration_sec,
         was_edited, transcript_reviewed, created_at
       FROM turns
       ${whereSql}
       ORDER BY created_at DESC, turn_index ASC
       LIMIT $${params.length + 1} OFFSET $${params.length + 2}`,
      [...params, pageSize, offset],
    ),
  ]);

  const items = listRes.rows.map((row) => ({
    ...row,
    duration_sec: Number(row.duration_sec || 0),
  }));

  return jsonResponse(200, {
    stats: {
      totalSamples: Number(statsRow?.total_samples || 0),
      reviewedSamples: Number(statsRow?.reviewed_samples || 0),
      editedCount: Number(statsRow?.edited_count || 0),
      verifiedUnchangedCount: Number(statsRow?.unchanged_count || 0),
      studentCount: Number(statsRow?.student_count || 0),
      teacherCount: Number(statsRow?.teacher_count || 0),
      assessmentCount: Number(statsRow?.assessment_count || 0),
      totalDurationSec: Number(statsRow?.total_duration_sec || 0),
    },
    items,
    total: Number(countRow?.cnt || 0),
    page,
    pageSize,
  });
}
