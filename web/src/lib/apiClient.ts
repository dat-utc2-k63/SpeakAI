export const APP_CONFIG = {
  DEFAULT_LLM_ENDPOINT:
    (process.env.NEXT_PUBLIC_DEFAULT_LLM_ENDPOINT || '').trim() ||
    'https://api.deepseek.com/chat/completions',
  DEFAULT_LLM_MODEL:
    (process.env.NEXT_PUBLIC_DEFAULT_LLM_MODEL || '').trim() || 'deepseek-flash',
  SPEAKAI_API_URL:
    (process.env.NEXT_PUBLIC_SPEAKAI_API_URL || '').trim().replace(/\/+$/, '') || '/gpu',
};

let memoryAccessToken: string | null = null;

export function setMemoryAccessToken(token: string | null): void {
  memoryAccessToken = token;
}

export function getMemoryAccessToken(): string | null {
  return memoryAccessToken;
}

export async function apiFetch<T = unknown>(url: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers || {});
  if (memoryAccessToken && !headers.has('Authorization')) {
    headers.set('Authorization', `Bearer ${memoryAccessToken}`);
  }
  const isFormData = typeof FormData !== 'undefined' && init.body instanceof FormData;
  if (!isFormData && init.body && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json');
  }

  const res = await fetch(url, {
    credentials: 'include',
    ...init,
    headers,
  });

  const payload = (await res.json().catch(() => null)) as Record<string, unknown> | null;
  if (!res.ok) {
    const errMsg =
      (payload && (typeof payload.error === 'string' ? payload.error : typeof payload.message === 'string' ? payload.message : '')) ||
      `Yêu cầu thất bại (HTTP ${res.status})`;
    throw new Error(errMsg);
  }
  return payload as T;
}
