import fs from 'node:fs/promises';
import path from 'node:path';
import { jsonResponse, requireActiveUser } from '@/lib/server/auth';
import { dbQuery } from '@/lib/server/db';
import { resolveSafeMediaPath } from '@/lib/server/media';
import { createZipReadableStream, type ZipEntryInput } from '@/lib/server/zip';

export const runtime = 'nodejs';

interface ExportTurnRow {
  assessment_id: string;
  assessment_title: string | null;
  turn_index: number;
  role: 'student' | 'teacher';
  student_name: string | null;
  teacher_prompt: string | null;
  asr_before: string;
  human_after: string;
  audio_url: string;
  full_audio_url: string | null;
  duration_sec: number;
  was_edited: boolean;
  transcript_reviewed: boolean;
  created_at: string | Date;
}

const VALID_DATE_RE = /^\d{4}-\d{2}-\d{2}$/;

function formatStamp(date: Date): string {
  const pad = (n: number) => String(n).padStart(2, '0');
  return `${date.getFullYear()}${pad(date.getMonth() + 1)}${pad(date.getDate())}-${pad(date.getHours())}${pad(date.getMinutes())}`;
}

function resolveApiMediaUrl(url: string | null | undefined): string | null {
  const raw = String(url || '').trim();
  if (!raw.startsWith('/api/media/')) return null;
  const rel = raw.slice('/api/media/'.length).split('?')[0];
  const segments = rel
    .split('/')
    .filter(Boolean)
    .map((seg) => {
      try {
        return decodeURIComponent(seg);
      } catch {
        return seg;
      }
    });
  return resolveSafeMediaPath(segments);
}

export async function GET(req: Request): Promise<Response> {
  const auth = await requireActiveUser(req, { roles: ['admin'] });
  if (!auth.ok) return auth.response;

  const { searchParams } = new URL(req.url);
  const roleRaw = (searchParams.get('role') || 'all').trim().toLowerCase();
  const role = roleRaw === 'student' || roleRaw === 'teacher' ? roleRaw : 'all';
  const reviewedOnly = searchParams.get('reviewedOnly') === 'true';
  const onlyEdited = searchParams.get('onlyEdited') === 'true';
  const includeFullAudio = searchParams.get('includeFullAudio') === 'true';
  const fromDate = (searchParams.get('fromDate') || '').trim();
  const toDate = (searchParams.get('toDate') || '').trim();

  const clauses: string[] = [
    "coalesce(trim(turn->>'transcript'), '') <> ''",
    "coalesce(trim(turn->>'audio'), '') LIKE '/api/media/%'",
  ];
  const params: unknown[] = [];

  if (role !== 'all') {
    params.push(role);
    clauses.push(
      `CASE WHEN lower(coalesce(turn->>'role', 'student')) IN ('t', 'teacher', 'interviewer', 'examiner') THEN 'teacher' ELSE 'student' END = $${params.length}`,
    );
  }
  if (reviewedOnly) {
    clauses.push("coalesce((a.result_json->>'transcript_reviewed')::boolean, false) = true");
  }
  if (onlyEdited) {
    clauses.push("coalesce((turn->>'was_edited')::boolean, false) = true");
  }
  if (fromDate && VALID_DATE_RE.test(fromDate)) {
    params.push(fromDate);
    clauses.push(`a.created_at >= $${params.length}::date`);
  }
  if (toDate && VALID_DATE_RE.test(toDate)) {
    params.push(toDate);
    clauses.push(`a.created_at < ($${params.length}::date + interval '1 day')`);
  }

  const queryRes = await dbQuery<ExportTurnRow>(
    `SELECT
        a.id::text AS assessment_id,
        coalesce(nullif(trim(a.result_json->>'title'), ''), 'Hội thoại 1-1') AS assessment_title,
        turn_ord::int AS turn_index,
        CASE
          WHEN lower(coalesce(turn->>'role', 'student')) IN ('t', 'teacher', 'interviewer', 'examiner')
          THEN 'teacher'
          ELSE 'student'
        END AS role,
        st.full_name AS student_name,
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
      WHERE a.saved = true AND ${clauses.join(' AND ')}
      ORDER BY a.created_at ASC, turn_ord ASC`,
    params,
  );

  const validEntries: Array<{
    row: ExportTurnRow;
    absPath: string;
    zipAudioName: string;
    fullAudioZipName: string | null;
    createdIso: string;
    mtime: Date;
  }> = [];
  const fullAudioMap = new Map<string, { absPath: string; zipName: string; mtime: Date }>();
  let skippedMissing = 0;

  for (const row of queryRes.rows) {
    const absPath = resolveApiMediaUrl(row.audio_url);
    if (!absPath) {
      skippedMissing += 1;
      continue;
    }
    try {
      const stat = await fs.stat(absPath);
      if (!stat.isFile()) {
        skippedMissing += 1;
        continue;
      }

      const ext = path.extname(absPath).toLowerCase() || '.wav';
      const padIdx = String(row.turn_index).padStart(3, '0');
      const zipAudioName = `audio/${row.assessment_id}_turn_${padIdx}${ext}`;

      let fullAudioZipName: string | null = null;
      if (includeFullAudio && row.full_audio_url) {
        const existingFull = fullAudioMap.get(row.assessment_id);
        if (existingFull) {
          fullAudioZipName = existingFull.zipName;
        } else {
          const fullAbs = resolveApiMediaUrl(row.full_audio_url);
          if (fullAbs) {
            try {
              const fStat = await fs.stat(fullAbs);
              if (fStat.isFile()) {
                const fExt = path.extname(fullAbs).toLowerCase() || '.webm';
                const fZip = `full_audio/${row.assessment_id}${fExt}`;
                fullAudioMap.set(row.assessment_id, { absPath: fullAbs, zipName: fZip, mtime: fStat.mtime });
                fullAudioZipName = fZip;
              }
            } catch {
              // Skip missing full audio silently
            }
          }
        }
      }

      const createdDate = row.created_at instanceof Date ? row.created_at : new Date(row.created_at);
      validEntries.push({
        row,
        absPath,
        zipAudioName,
        fullAudioZipName,
        createdIso: Number.isNaN(createdDate.getTime()) ? '' : createdDate.toISOString(),
        mtime: stat.mtime,
      });
    } catch {
      skippedMissing += 1;
    }
  }

  if (validEntries.length === 0) {
    return jsonResponse(404, {
      error: 'Chưa có mẫu audio nào trong lịch sử chấm đã lưu khớp bộ lọc để tải xuống.',
    });
  }

  const editedCount = validEntries.filter((e) => Boolean(e.row.was_edited)).length;
  const reviewedCount = validEntries.filter((e) => Boolean(e.row.transcript_reviewed)).length;
  const totalDurationSec = validEntries.reduce((sum, e) => sum + Number(e.row.duration_sec || 0), 0);
  const now = new Date();

  const metadataLines = validEntries.map((entry) => {
    const rec: Record<string, unknown> = {
      id: `${entry.row.assessment_id}#${entry.row.turn_index}`,
      assessment_id: entry.row.assessment_id,
      turn_index: entry.row.turn_index,
      audio: entry.zipAudioName,
      text: String(entry.row.human_after || '').trim(),
      asr_before: String(entry.row.asr_before || '').trim(),
      was_edited: Boolean(entry.row.was_edited),
      transcript_reviewed: Boolean(entry.row.transcript_reviewed),
      teacher_prompt: String(entry.row.teacher_prompt || '').trim(),
      role: entry.row.role,
      student_name: entry.row.student_name,
      duration_sec: Number(entry.row.duration_sec || 0),
      created_at: entry.createdIso,
    };
    if (entry.fullAudioZipName) {
      rec.full_audio = entry.fullAudioZipName;
    }
    return JSON.stringify(rec);
  });
  const metadataBuffer = Buffer.from(`${metadataLines.join('\n')}\n`, 'utf8');

  const readmeText = [
    'SpeakAI-Eval — ASR Fine-tuning Dataset Export (from Saved Assessments)',
    '======================================================================',
    `Exported at       : ${now.toISOString()}`,
    `Source table      : public.assessments (saved = true)`,
    `Total turn clips  : ${validEntries.length}`,
    `Reviewed turns    : ${reviewedCount}`,
    `Edited turns      : ${editedCount}`,
    `Full audio files  : ${fullAudioMap.size}`,
    `Skipped missing   : ${skippedMissing}`,
    `Total duration    : ${totalDurationSec.toFixed(1)}s (${(totalDurationSec / 60).toFixed(2)} min)`,
    `Filters           : role=${role}, reviewedOnly=${reviewedOnly}, onlyEdited=${onlyEdited}, fromDate=${fromDate || '-'}, toDate=${toDate || '-'}`,
    '',
    'Files:',
    '  - metadata.jsonl : One JSON object per line ("audio", "text", "asr_before", "was_edited", ...)',
    '  - audio/*        : Turn audio clips referenced by metadata.jsonl',
    ...(includeFullAudio ? ['  - full_audio/*   : Original full conversation recordings'] : []),
    '',
    'Quick load with Python / HuggingFace Datasets:',
    '  from datasets import load_dataset, Audio',
    '  ds = load_dataset("json", data_files="metadata.jsonl", split="train")',
    '  ds = ds.cast_column("audio", Audio(sampling_rate=16000))',
    '',
  ].join('\n');
  const readmeBuffer = Buffer.from(readmeText, 'utf8');

  async function* generateZipEntries(): AsyncGenerator<ZipEntryInput> {
    yield { name: 'README.txt', data: readmeBuffer, mtime: now };
    yield { name: 'metadata.jsonl', data: metadataBuffer, mtime: now };
    for (const entry of validEntries) {
      const audioBytes = await fs.readFile(entry.absPath);
      yield {
        name: entry.zipAudioName,
        data: audioBytes,
        mtime: entry.mtime,
      };
    }
    for (const fullItem of fullAudioMap.values()) {
      const fullBytes = await fs.readFile(fullItem.absPath);
      yield {
        name: fullItem.zipName,
        data: fullBytes,
        mtime: fullItem.mtime,
      };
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
      'X-Dataset-Export-Count': String(validEntries.length),
      'X-Dataset-Skipped-Missing': String(skippedMissing),
    },
  });
}
