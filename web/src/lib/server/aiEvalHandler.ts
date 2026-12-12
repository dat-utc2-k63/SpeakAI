import { jsonResponse, requireActiveUser } from './auth';
import { dbQueryOne } from './db';
import { getServerEnv } from './env';

const DEFAULT_ENDPOINT = 'https://api.deepseek.com/chat/completions';
const DEFAULT_MODEL = 'deepseek-flash';

export type FetchLike = typeof fetch;

export interface AiEvalDependencies {
  env?: Record<string, string | undefined>;
  fetchImpl?: FetchLike;
}

function corsHeaders(): Record<string, string> {
  return {
    'Access-Control-Allow-Origin': '*',
    'Access-Control-Allow-Methods': 'POST, OPTIONS',
    'Access-Control-Allow-Headers': 'Content-Type, Authorization',
    'Cache-Control': 'no-store',
  };
}

function aiJsonResponse(status: number, payload: Record<string, unknown>): Response {
  return new Response(JSON.stringify(payload), {
    status,
    headers: {
      ...corsHeaders(),
      'Content-Type': 'application/json; charset=utf-8',
    },
  });
}

export function createAiEvalOptionsResponse(): Response {
  return new Response(null, {
    status: 204,
    headers: corsHeaders(),
  });
}

export async function handleAiEvalRequest(req: Request, deps: AiEvalDependencies = {}): Promise<Response> {
  if (req.method === 'OPTIONS') {
    return createAiEvalOptionsResponse();
  }
  if (req.method !== 'POST') {
    return aiJsonResponse(405, { success: false, error: 'Method Not Allowed' });
  }

  const authCheck = await requireActiveUser(req);
  if (!authCheck.ok) {
    return jsonResponse(authCheck.response.status, await authCheck.response.json(), corsHeaders());
  }
  const profile = authCheck.user;

  let body: Record<string, unknown>;
  try {
    body = (await req.json()) as Record<string, unknown>;
  } catch {
    return aiJsonResponse(400, { success: false, error: 'Payload JSON không hợp lệ.' });
  }

  const action = String(body?.action || '').trim();
  if (!['ping_test', 'eval_answer', 'eval_conversation'].includes(action)) {
    return aiJsonResponse(400, { success: false, error: `Action không hợp lệ: ${action}` });
  }

  if (action === 'ping_test' && profile.role !== 'admin') {
    return aiJsonResponse(403, {
      success: false,
      error: 'Chỉ Quản trị viên mới được phép kiểm tra kết nối AI.',
    });
  }
  if (action === 'eval_conversation' && !['teacher', 'admin'].includes(profile.role)) {
    return aiJsonResponse(403, {
      success: false,
      error: 'Chỉ Giáo viên hoặc Quản trị viên mới được đánh giá hội thoại 1-1.',
    });
  }

  const fetchImpl = deps.fetchImpl || globalThis.fetch;
  const env = getServerEnv(deps.env);

  let storedSettings: {
    llm_api_key?: string | null;
    llm_api_url?: string | null;
    llm_model?: string | null;
  } | null = null;
  try {
    storedSettings = await dbQueryOne<{
      llm_api_key: string | null;
      llm_api_url: string | null;
      llm_model: string | null;
    }>('SELECT llm_api_key, llm_api_url, llm_model FROM public.global_settings WHERE id = 1 LIMIT 1');
  } catch {
    storedSettings = null;
  }

  const defaultEndpoint = String(
    storedSettings?.llm_api_url || env.DEFAULT_LLM_ENDPOINT || DEFAULT_ENDPOINT,
  ).trim();
  const defaultModel = String(
    storedSettings?.llm_model || env.DEFAULT_LLM_MODEL || DEFAULT_MODEL,
  ).trim();
  const storedApiKey = String(storedSettings?.llm_api_key || env.LLM_API_KEY || '').trim();

  if (action === 'ping_test') {
    const draft =
      body?.draftConfig && typeof body.draftConfig === 'object'
        ? (body.draftConfig as Record<string, unknown>)
        : {};
    const testKey = String(draft.apiKey || storedApiKey || '').trim();
    const testUrl = String(draft.apiUrl || defaultEndpoint).trim();
    const testModel = String(draft.model || defaultModel).trim();

    if (!testKey) {
      return aiJsonResponse(400, { success: false, error: 'Chưa có AI API Key để kiểm tra.' });
    }

    try {
      const aiRes = await fetchImpl(testUrl, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${testKey}`,
        },
        body: JSON.stringify({
          model: testModel,
          messages: [{ role: 'user', content: 'Ping test. Reply with "OK".' }],
          max_tokens: 16,
          thinking: { type: 'disabled' },
        }),
        signal: AbortSignal.timeout(20000),
      });
      if (!aiRes.ok) {
        const errText = await aiRes.text().catch(() => '');
        return aiJsonResponse(502, {
          success: false,
          error: `API Lỗi HTTP ${aiRes.status}: ${errText.slice(0, 200) || aiRes.statusText}`,
        });
      }
      const data = (await aiRes.json()) as {
        model?: string;
        choices?: Array<{ message?: { content?: string } }>;
      };
      return aiJsonResponse(200, {
        success: true,
        model: data?.model || testModel,
        reply: String(data?.choices?.[0]?.message?.content || '').trim(),
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      return aiJsonResponse(502, { success: false, error: `Không kết nối được AI API: ${msg}` });
    }
  }

  if (!storedApiKey) {
    return aiJsonResponse(503, {
      success: false,
      code: 'AI_KEY_MISSING',
      error: 'Chưa cấu hình AI API Key trên hệ thống.',
    });
  }

  const rawMessages = body?.messages;
  if (!Array.isArray(rawMessages) || rawMessages.length < 1 || rawMessages.length > 2) {
    return aiJsonResponse(400, {
      success: false,
      error: 'Danh sách messages không hợp lệ (chỉ chấp nhận 1-2 messages).',
    });
  }

  const safeMessages: Array<{ role: string; content: unknown }> = [];
  for (const msg of rawMessages) {
    if (!msg || typeof msg !== 'object') {
      return aiJsonResponse(400, { success: false, error: 'Cấu trúc message không hợp lệ.' });
    }
    const m = msg as { role?: string; content?: unknown };
    if (!m.role || !['system', 'user'].includes(m.role) || m.content == null) {
      return aiJsonResponse(400, { success: false, error: 'Cấu trúc message không hợp lệ.' });
    }
    safeMessages.push({ role: m.role, content: m.content });
  }

  const hasTemp = body?.temperature !== undefined && body?.temperature !== null && body?.temperature !== '';
  const temperatureRaw = hasTemp ? Number(body?.temperature) : 0.0;
  const temperature = Number.isFinite(temperatureRaw) ? Math.min(1, Math.max(0, temperatureRaw)) : 0.0;

  const payload: Record<string, unknown> = {
    model: defaultModel,
    messages: safeMessages,
    temperature,
    max_tokens: 1024,
    thinking: { type: 'disabled' },
  };
  if (body?.response_format !== 'text') {
    payload.response_format = { type: 'json_object' };
  }

  try {
    const upstreamRes = await fetchImpl(defaultEndpoint, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${storedApiKey}`,
      },
      body: JSON.stringify(payload),
      signal: AbortSignal.timeout(45000),
    });

    if (!upstreamRes.ok) {
      const errText = await upstreamRes.text().catch(() => '');
      return aiJsonResponse(502, {
        success: false,
        error: `Upstream AI API HTTP ${upstreamRes.status}: ${errText.slice(0, 200)}`,
      });
    }

    const data = (await upstreamRes.json()) as {
      model?: string;
      choices?: Array<{ message?: { content?: string } }>;
    };
    const content = String(data?.choices?.[0]?.message?.content || '');
    return aiJsonResponse(200, {
      success: true,
      content,
      model: data?.model || defaultModel,
    });
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    return aiJsonResponse(502, {
      success: false,
      error: `Lỗi gọi Upstream AI API: ${msg}`,
    });
  }
}
