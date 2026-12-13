import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { jsonResponse, requireActiveUser } from '@/lib/server/auth';
import { getServerEnv } from '@/lib/server/env';
import { saveMediaFile } from '@/lib/server/media';

export const runtime = 'nodejs';

function extractAudioRelPath(rawUrl: string): string | null {
  const clean = String(rawUrl || '').trim().split('?')[0].split('#')[0];
  let pathname = clean;
  if (/^https?:\/\//i.test(clean)) {
    try {
      pathname = new URL(clean).pathname;
    } catch {
      return null;
    }
  }
  const match = pathname.match(/^\/(?:gpu\/)?audio\/(.+)$/i);
  if (!match || !match[1]) return null;
  let decoded = match[1];
  try {
    decoded = decodeURIComponent(decoded);
  } catch {
    return null;
  }
  const parts = decoded.replace(/\\/g, '/').split('/').filter(Boolean);
  if (parts.length === 0 || parts.some((seg) => seg === '.' || seg === '..' || seg.includes('\0'))) {
    return null;
  }
  return parts.join('/');
}

async function importClipToMedia(
  rawUrl: string,
  suffix: string,
  ownerId: string,
  internalBase: string,
  audioTempRoot: string,
  batchIdx = 0,
): Promise<string> {
  const trimmed = String(rawUrl || '').trim();
  if (!trimmed) return trimmed;
  if (trimmed.startsWith('/api/media/') || trimmed.includes('/api/media/')) {
    return trimmed;
  }

  const relPath = extractAudioRelPath(trimmed);
  const ext = trimmed.split('.').pop()?.split('?')[0]?.replace(/[^A-Za-z0-9]/g, '') || 'wav';
  const safeSuffix = String(suffix || 'clip').replace(/[^A-Za-z0-9._-]/g, '_');
  const outName = `extracted_${Date.now()}_${batchIdx}_${safeSuffix}.${ext}`;

  // 1. Fast local-disk copy when Next.js & FastAPI share the same VPS filesystem (no HTTP round-trip)
  if (relPath && audioTempRoot) {
    const resolvedRoot = path.resolve(audioTempRoot);
    const localSrc = path.resolve(resolvedRoot, ...relPath.split('/'));
    if (localSrc.startsWith(resolvedRoot + path.sep)) {
      try {
        const data = await fs.readFile(localSrc);
        const saved = await saveMediaFile('conversations', ownerId, outName, data);
        return saved.publicUrl;
      } catch {
        // Fallback cleanly to internal loopback HTTP
      }
    }
  }

  // 2. Rewrite ANY /(gpu/)?audio/... URL strictly to internal loopback so VPS NAT never loops back
  const fetchTarget = relPath ? `${internalBase}/audio/${relPath}` : trimmed;
  try {
    const resp = await fetch(fetchTarget, { signal: AbortSignal.timeout(8000) });
    if (!resp.ok) {
      return trimmed;
    }
    const arr = await resp.arrayBuffer();
    const saved = await saveMediaFile('conversations', ownerId, outName, Buffer.from(arr));
    return saved.publicUrl;
  } catch {
    return trimmed;
  }
}

export async function POST(req: Request): Promise<Response> {
  const auth = await requireActiveUser(req);
  if (!auth.ok) return auth.response;

  const contentType = String(req.headers.get('content-type') || '').toLowerCase();

  // JSON mode: single or batch import of temporary turn clips into persistent media volume
  if (contentType.includes('application/json')) {
    let body: {
      url?: string;
      suffix?: string;
      folder?: string;
      items?: Array<{ url?: string; suffix?: string }>;
    };
    try {
      body = (await req.json()) as {
        url?: string;
        suffix?: string;
        folder?: string;
        items?: Array<{ url?: string; suffix?: string }>;
      };
    } catch {
      return jsonResponse(400, { error: 'Payload JSON không hợp lệ.' });
    }

    const env = getServerEnv();
    const internalBase = String(env.INTERNAL_SPEAKAI_API_URL || 'http://127.0.0.1:8000').replace(/\/+$/, '');
    const audioTempRoot = String(env.SPEAKAI_AUDIO_TEMP_DIR || path.join(os.tmpdir(), 'SpeakAI_Audio'));

    if (Array.isArray(body.items)) {
      const boundedItems = body.items.slice(0, 100);
      const urls = await Promise.all(
        boundedItems.map((item, idx) =>
          importClipToMedia(
            String(item?.url || ''),
            String(item?.suffix || `turn_${idx}`),
            auth.user.id,
            internalBase,
            audioTempRoot,
            idx,
          ),
        ),
      );
      return jsonResponse(200, { success: true, urls });
    }

    const rawUrl = String(body.url || '').trim();
    if (!rawUrl) {
      return jsonResponse(400, { error: 'Thiếu đường dẫn tệp audio cần lưu.' });
    }
    const url = await importClipToMedia(
      rawUrl,
      String(body.suffix || 'clip'),
      auth.user.id,
      internalBase,
      audioTempRoot,
      0,
    );
    return jsonResponse(200, { success: true, url });
  }

  // Multipart form upload mode
  let form: FormData;
  try {
    form = await req.formData();
  } catch {
    return jsonResponse(400, { error: 'Dữ liệu form upload không hợp lệ.' });
  }

  const file = form.get('file');
  if (!(file instanceof File)) {
    return jsonResponse(400, { error: 'Không tìm thấy tệp âm thanh tải lên.' });
  }

  const folder = String(form.get('folder') || 'practice').trim();
  const rawName = String(form.get('filename') || file.name || `audio_${Date.now()}.webm`);
  const useUniquePrefix = String(form.get('unique') || 'false') === 'true';
  const finalName = useUniquePrefix ? `${Date.now()}_${rawName}` : rawName;

  try {
    const buffer = Buffer.from(await file.arrayBuffer());
    const saved = await saveMediaFile(folder, auth.user.id, finalName, buffer);
    return jsonResponse(200, { success: true, url: saved.publicUrl });
  } catch (err) {
    return jsonResponse(400, {
      error: err instanceof Error ? err.message : 'Lỗi lưu tệp âm thanh.',
    });
  }
}
