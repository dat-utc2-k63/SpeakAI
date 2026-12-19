import { getServerEnv } from '@/lib/server/env';
import { createZipReadableStream, type ZipEntryInput } from '@/lib/server/zip';

export const runtime = 'nodejs';

interface TurnLike {
  role?: string;
  transcript?: string;
  asr_before?: string;
  was_edited?: boolean;
  teacher_prompt?: string;
  audio?: string;
  duration_sec?: number;
}

interface AssessmentRow {
  id: string;
  student_id: string | null;
  audio_url: string | null;
  created_at: string;
  result_json: {
    title?: string;
    transcript_reviewed?: boolean;
    dialogue?: { turns?: TurnLike[] };
    turns?: TurnLike[];
  } | null;
}

function jsonResponse(status: number, payload: Record<string, unknown>): Response {
  return new Response(JSON.stringify(payload), {
    status,
    headers: {
      'Content-Type': 'application/json; charset=utf-8',
      'Cache-Control': 'no-store',
    },
  });
}

function formatStamp(date: Date): string {
  const pad = (n: number) => String(n).padStart(2, '0');
  return `${date.getFullYear()}${pad(date.getMonth() + 1)}${pad(date.getDate())}-${pad(date.getHours())}${pad(date.getMinutes())}`;
}

function extFromUrl(rawUrl: string, fallback = '.wav'): string {
  try {
    const pathname = new URL(rawUrl).pathname;
    const last = pathname.split('/').pop() || '';
    const dot = last.lastIndexOf('.');
    if (dot >= 0 && dot < last.length - 1) {
      const ext = last.slice(dot).toLowerCase();
      if (/^\.[a-z0-9]{2,5}$/.test(ext)) return ext;
    }
  } catch {
    // ignore invalid URL
  }
  return fallback;
}

function isAllowedStorageUrl(rawUrl: string, supabaseUrl: string): boolean {
  const prefix = `${supabaseUrl.replace(/\/+$/, '')}/storage/v1/object/`;
  return rawUrl.startsWith(prefix);
}

async function verifyAdminCaller(
  req: Request,
  supabaseUrl: string,
  supabaseAnonKey: string,
  serviceRoleKey: string,
): Promise<{ ok: true } | { ok: false; response: Response }> {
  const authHeader = String(req.headers.get('authorization') || '');
  const match = authHeader.match(/^Bearer\s+(.+)$/i);
  const jwt = match ? match[1].trim() : '';
  if (!jwt) {
    return {
      ok: false,
      response: jsonResponse(401, { error: 'Thiếu token xác thực Quản trị viên.' }),
    };
  }

  const userRes = await fetch(`${supabaseUrl}/auth/v1/user`, {
    method: 'GET',
    headers: { apikey: supabaseAnonKey, Authorization: `Bearer ${jwt}` },
    cache: 'no-store',
  });
  if (!userRes.ok) {
    return {
      ok: false,
      response: jsonResponse(401, { error: 'Phiên đăng nhập không hợp lệ hoặc đã hết hạn.' }),
    };
  }
  const userJson = (await userRes.json().catch(() => ({}))) as { id?: string };
  if (!userJson.id) {
    return {
      ok: false,
      response: jsonResponse(401, { error: 'Không xác định được tài khoản.' }),
    };
  }

  const profRes = await fetch(
    `${supabaseUrl}/rest/v1/profiles?id=eq.${encodeURIComponent(userJson.id)}&select=role,status`,
    {
      method: 'GET',
      headers: {
        apikey: serviceRoleKey,
        Authorization: `Bearer ${serviceRoleKey}`,
      },
      cache: 'no-store',
    },
  );
  const profRows = (await profRes.json().catch(() => [])) as Array<{ role?: string; status?: string }>;
  const profile = profRows[0];
  if (!profile || profile.role !== 'admin' || profile.status !== 'active') {
    return {
      ok: false,
      response: jsonResponse(403, { error: 'Chỉ Quản trị viên đang hoạt động mới có quyền tải xuống dataset.' }),
    };
  }
  return { ok: true };
}

export async function GET(req: Request): Promise<Response> {
  const env = getServerEnv();
  const supabaseUrl = (env.NEXT_PUBLIC_SUPABASE_URL || '').replace(/\/+$/, '');
  const supabaseAnonKey = env.NEXT_PUBLIC_SUPABASE_ANON_KEY || '';
  const serviceRoleKey = env.SUPABASE_SERVICE_ROLE_KEY || '';

  if (!supabaseUrl || !supabaseAnonKey || !serviceRoleKey) {
    return jsonResponse(500, { error: 'Thiếu cấu hình Supabase trên máy chủ.' });
  }

  const auth = await verifyAdminCaller(req, supabaseUrl, supabaseAnonKey, serviceRoleKey);
  if (!auth.ok) return auth.response;

  const { searchParams } = new URL(req.url);
  const roleRaw = (searchParams.get('role') || 'all').trim().toLowerCase();
  const role = roleRaw === 'student' || roleRaw === 'teacher' ? roleRaw : 'all';
  const reviewedOnly = searchParams.get('reviewedOnly') === 'true';
  const onlyEdited = searchParams.get('onlyEdited') === 'true';
  const includeFullAudio = searchParams.get('includeFullAudio') === 'true';
  const fromDate = (searchParams.get('fromDate') || '').trim();
  const toDate = (searchParams.get('toDate') || '').trim();

  const filters = ['saved=eq.true', 'select=id,student_id,audio_url,created_at,result_json', 'order=created_at.asc', 'limit=1000'];
  if (/^\d{4}-\d{2}-\d{2}$/.test(fromDate)) {
    filters.push(`created_at=gte.${encodeURIComponent(`${fromDate}T00:00:00Z`)}`);
  }
  if (/^\d{4}-\d{2}-\d{2}$/.test(toDate)) {
    filters.push(`created_at=lte.${encodeURIComponent(`${toDate}T23:59:59Z`)}`);
  }

  const res = await fetch(`${supabaseUrl}/rest/v1/assessments?${filters.join('&')}`, {
    method: 'GET',
    headers: {
      apikey: serviceRoleKey,
      Authorization: `Bearer ${serviceRoleKey}`,
    },
    cache: 'no-store',
  });
  if (!res.ok) {
    return jsonResponse(502, { error: 'Không thể truy vấn bảng assessments từ Supabase.' });
  }

  const assessments = (await res.json().catch(() => [])) as AssessmentRow[];
  const studentIds = Array.from(
    new Set(assessments.map((a) => a.student_id).filter((x): x is string => Boolean(x))),
  );
  const studentNames = new Map<string, string>();
  if (studentIds.length > 0) {
    const profRes = await fetch(
      `${supabaseUrl}/rest/v1/profiles?id=in.(${studentIds.map(encodeURIComponent).join(',')})&select=id,full_name`,
      {
        method: 'GET',
        headers: { apikey: serviceRoleKey, Authorization: `Bearer ${serviceRoleKey}` },
        cache: 'no-store',
      },
    );
    const profs = (await profRes.json().catch(() => [])) as Array<{ id: string; full_name?: string | null }>;
    for (const p of profs) {
      if (p.id && p.full_name) studentNames.set(p.id, p.full_name);
    }
  }

  const validTurns: Array<{
    assessmentId: string;
    turnIndex: number;
    audioUrl: string;
    zipAudioName: string;
    fullAudioZipName: string | null;
    record: Record<string, unknown>;
  }> = [];
  const fullAudioMap = new Map<string, { url: string; zipName: string }>();

  for (const a of assessments) {
    const rj = a.result_json;
    const reviewed = Boolean(rj?.transcript_reviewed);
    if (reviewedOnly && !reviewed) continue;

    const turns = rj?.dialogue?.turns || rj?.turns || [];
    const studentName = a.student_id ? studentNames.get(a.student_id) || null : null;

    turns.forEach((turn, idx) => {
      const text = String(turn?.transcript || '').trim();
      const audioUrl = String(turn?.audio || '').trim();
      if (!text || !isAllowedStorageUrl(audioUrl, supabaseUrl)) return;

      const rawRole = String(turn?.role || 'student').trim().toLowerCase();
      const roleNorm: 'teacher' | 'student' =
        rawRole === 't' || rawRole === 'teacher' || rawRole === 'interviewer' || rawRole === 'examiner'
          ? 'teacher'
          : 'student';
      if (role !== 'all' && roleNorm !== role) return;

      const wasEdited = Boolean(turn?.was_edited);
      if (onlyEdited && !wasEdited) return;

      const turnIndex = idx + 1;
      const ext = extFromUrl(audioUrl, '.wav');
      const zipAudioName = `audio/${a.id}_turn_${String(turnIndex).padStart(3, '0')}${ext}`;

      let fullAudioZipName: string | null = null;
      if (includeFullAudio && a.audio_url && isAllowedStorageUrl(a.audio_url, supabaseUrl)) {
        const fExt = extFromUrl(a.audio_url, '.webm');
        const fZip = `full_audio/${a.id}${fExt}`;
        fullAudioMap.set(a.id, { url: a.audio_url, zipName: fZip });
        fullAudioZipName = fZip;
      }

      const rec: Record<string, unknown> = {
        id: `${a.id}#${turnIndex}`,
        assessment_id: a.id,
        turn_index: turnIndex,
        audio: zipAudioName,
        text,
        asr_before: String(turn?.asr_before || text).trim(),
        was_edited: wasEdited,
        transcript_reviewed: reviewed,
        teacher_prompt: String(turn?.teacher_prompt || '').trim(),
        role: roleNorm,
        student_name: studentName,
        duration_sec: Number(turn?.duration_sec || 0),
        created_at: a.created_at,
      };
      if (fullAudioZipName) rec.full_audio = fullAudioZipName;

      validTurns.push({
        assessmentId: a.id,
        turnIndex,
        audioUrl,
        zipAudioName,
        fullAudioZipName,
        record: rec,
      });
    });
  }

  if (validTurns.length === 0) {
    return jsonResponse(404, {
      error: 'Chưa có mẫu audio nào trong lịch sử chấm đã lưu khớp bộ lọc để tải xuống.',
    });
  }

  const editedCount = validTurns.filter((t) => Boolean(t.record.was_edited)).length;
  const reviewedCount = validTurns.filter((t) => Boolean(t.record.transcript_reviewed)).length;
  const totalDurationSec = validTurns.reduce((sum, t) => sum + Number(t.record.duration_sec || 0), 0);
  const now = new Date();

  const metadataBuffer = Buffer.from(
    `${validTurns.map((t) => JSON.stringify(t.record)).join('\n')}\n`,
    'utf8',
  );
  const readmeBuffer = Buffer.from(
    [
      'SpeakAI-Eval — ASR Fine-tuning Dataset Export (Supabase Saved Assessments)',
      '=========================================================================',
      `Exported at       : ${now.toISOString()}`,
      `Total turn clips  : ${validTurns.length}`,
      `Reviewed turns    : ${reviewedCount}`,
      `Edited turns      : ${editedCount}`,
      `Full audio files  : ${fullAudioMap.size}`,
      `Total duration    : ${totalDurationSec.toFixed(1)}s (${(totalDurationSec / 60).toFixed(2)} min)`,
      `Filters           : role=${role}, reviewedOnly=${reviewedOnly}, onlyEdited=${onlyEdited}, fromDate=${fromDate || '-'}, toDate=${toDate || '-'}`,
      '',
    ].join('\n'),
    'utf8',
  );

  async function* generateZipEntries(): AsyncGenerator<ZipEntryInput> {
    yield { name: 'README.txt', data: readmeBuffer, mtime: now };
    yield { name: 'metadata.jsonl', data: metadataBuffer, mtime: now };
    for (const item of validTurns) {
      const fRes = await fetch(item.audioUrl);
      if (!fRes.ok) continue;
      const buf = Buffer.from(await fRes.arrayBuffer());
      yield { name: item.zipAudioName, data: buf, mtime: now };
    }
    for (const fullItem of fullAudioMap.values()) {
      const fRes = await fetch(fullItem.url);
      if (!fRes.ok) continue;
      const buf = Buffer.from(await fRes.arrayBuffer());
      yield { name: fullItem.zipName, data: buf, mtime: now };
    }
  }

  const zipStream = createZipReadableStream(generateZipEntries());
  const filename = `speakai-asr-dataset-${formatStamp(now)}.zip`;

  return new Response(zipStream, {
    status: 200,
    headers: {
      'Content-Type': 'application/zip',
      'Content-Disposition': `attachment; filename="${filename}"`,
      'Cache-Control': 'no-store',
      'X-Dataset-Export-Count': String(validTurns.length),
    },
  });
}
