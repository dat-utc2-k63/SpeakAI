import fs from 'node:fs/promises';
import { createReadStream } from 'node:fs';
import path from 'node:path';
import { Readable } from 'node:stream';
import { getServerEnv } from '@/lib/server/env';
import { getMediaRoot, getMimeType, resolveSafeMediaPath } from '@/lib/server/media';

export const runtime = 'nodejs';

export async function GET(
  req: Request,
  context: { params: Promise<{ path: string[] }> },
): Promise<Response> {
  const { path: rawSegments } = await context.params;
  const decodedSegments = (rawSegments || []).map((s) => decodeURIComponent(s));
  const targetPath = resolveSafeMediaPath(decodedSegments);
  if (!targetPath) {
    return new Response('Invalid media path', { status: 400 });
  }

  let stat: Awaited<ReturnType<typeof fs.stat>>;
  try {
    stat = await fs.stat(targetPath);
    if (!stat.isFile()) {
      return new Response('Not found', { status: 404 });
    }
  } catch {
    return new Response('Not found', { status: 404 });
  }

  const totalSize = stat.size;
  const contentType = getMimeType(targetPath);

  const env = getServerEnv();
  if (env.NGINX_ACCEL_MEDIA === 'true') {
    const relEncoded = path
      .relative(getMediaRoot(), targetPath)
      .split(path.sep)
      .map(encodeURIComponent)
      .join('/');
    return new Response(null, {
      status: 200,
      headers: {
        'X-Accel-Redirect': `/_internal_media/${relEncoded}`,
        'Content-Type': contentType,
        'Cache-Control': 'public, max-age=3600',
      },
    });
  }

  const rangeHeader = req.headers.get('range');

  if (rangeHeader) {
    const match = /^bytes=(\d*)-(\d*)$/i.exec(rangeHeader.trim());
    if (match) {
      const start = match[1] ? Number(match[1]) : 0;
      const end = match[2] ? Math.min(totalSize - 1, Number(match[2])) : totalSize - 1;
      if (Number.isFinite(start) && Number.isFinite(end) && start <= end && start < totalSize) {
        const chunkSize = end - start + 1;
        const stream = createReadStream(targetPath, { start, end });
        return new Response(Readable.toWeb(stream) as ReadableStream, {
          status: 206,
          headers: {
            'Content-Range': `bytes ${start}-${end}/${totalSize}`,
            'Accept-Ranges': 'bytes',
            'Content-Length': String(chunkSize),
            'Content-Type': contentType,
            'Cache-Control': 'public, max-age=3600',
          },
        });
      }
      return new Response(null, {
        status: 416,
        headers: { 'Content-Range': `bytes */${totalSize}` },
      });
    }
  }

  const stream = createReadStream(targetPath);
  return new Response(Readable.toWeb(stream) as ReadableStream, {
    status: 200,
    headers: {
      'Accept-Ranges': 'bytes',
      'Content-Length': String(totalSize),
      'Content-Type': contentType,
      'Cache-Control': 'public, max-age=3600',
    },
  });
}
