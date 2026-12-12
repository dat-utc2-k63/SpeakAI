import { jsonResponse, requireActiveUser } from '@/lib/server/auth';
import { dbQueryOne, ensureAdminSeeded } from '@/lib/server/db';
import { getServerEnv } from '@/lib/server/env';

export const runtime = 'nodejs';

export async function GET(): Promise<Response> {
  try {
    await ensureAdminSeeded().catch(() => {});
    const env = getServerEnv();
    const row = await dbQueryOne<{
      api_url: string | null;
      llm_api_url: string | null;
      llm_model: string | null;
    }>('SELECT api_url, llm_api_url, llm_model FROM public.global_settings WHERE id = 1 LIMIT 1');

    return jsonResponse(200, {
      api_url: (row?.api_url || env.SPEAKAI_PUBLIC_API_URL || '/gpu').trim(),
      llm_api_url: (row?.llm_api_url || env.DEFAULT_LLM_ENDPOINT || 'https://api.deepseek.com/chat/completions').trim(),
      llm_model: (row?.llm_model || env.DEFAULT_LLM_MODEL || 'deepseek-flash').trim(),
    });
  } catch {
    const env = getServerEnv();
    return jsonResponse(200, {
      api_url: env.SPEAKAI_PUBLIC_API_URL || '/gpu',
      llm_api_url: env.DEFAULT_LLM_ENDPOINT || 'https://api.deepseek.com/chat/completions',
      llm_model: env.DEFAULT_LLM_MODEL || 'deepseek-flash',
    });
  }
}

export async function PUT(req: Request): Promise<Response> {
  const auth = await requireActiveUser(req, { roles: ['admin'] });
  if (!auth.ok) return auth.response;

  let body: { api_url?: string };
  try {
    body = (await req.json()) as { api_url?: string };
  } catch {
    return jsonResponse(400, { error: 'Dữ liệu không hợp lệ.' });
  }

  const nextUrl = String(body?.api_url || '').trim().replace(/\/+$/, '') || '/gpu';
  const updated = await dbQueryOne<{ id: number; api_url: string; updated_at: string }>(
    `INSERT INTO public.global_settings (id, api_url, updated_at)
     VALUES (1, $1, timezone('utc'::text, now()))
     ON CONFLICT (id) DO UPDATE
       SET api_url = EXCLUDED.api_url,
           updated_at = timezone('utc'::text, now())
     RETURNING id, api_url, updated_at`,
    [nextUrl],
  );

  return jsonResponse(200, updated || { id: 1, api_url: nextUrl });
}
