import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

let cachedFallback: Record<string, string> | null = null;

function resolveRepoRoot(): string {
  const candidates = [
    process.cwd(),
    path.resolve(process.cwd(), '..'),
    path.resolve(process.cwd(), '..', '..'),
    path.resolve(process.cwd(), '..', '..', '..'),
  ];
  for (const dir of candidates) {
    if (
      fs.existsSync(path.join(dir, 'backend_api.py')) ||
      fs.existsSync(path.join(dir, 'db', 'schema.sql')) ||
      fs.existsSync(path.join(dir, '.env'))
    ) {
      return dir;
    }
  }
  return path.resolve(process.cwd(), '..');
}

function readRepoEnvFallback(): Record<string, string> {
  if (cachedFallback) return cachedFallback;
  const result: Record<string, string> = {};
  const candidates = [
    path.resolve(process.cwd(), '.env.local'),
    path.resolve(process.cwd(), '.env'),
    path.resolve(process.cwd(), '..', '.env'),
    path.resolve(process.cwd(), '..', '..', '.env'),
    path.resolve(process.cwd(), '..', '..', '..', '.env'),
  ];

  for (const filePath of candidates) {
    if (!fs.existsSync(filePath)) continue;
    const raw = fs.readFileSync(filePath, 'utf8');
    for (const lineRaw of raw.split(/\r?\n/)) {
      const line = lineRaw.trim();
      if (!line || line.startsWith('#') || !line.includes('=')) continue;
      const eqIdx = line.indexOf('=');
      const key = line.slice(0, eqIdx).trim();
      if (!key || result[key]) continue;
      let val = line.slice(eqIdx + 1).trim();
      if (
        val.length >= 2 &&
        ((val.startsWith('"') && val.endsWith('"')) || (val.startsWith("'") && val.endsWith("'")))
      ) {
        val = val.slice(1, -1);
      }
      result[key] = val;
    }
  }
  cachedFallback = result;
  return result;
}

export function getServerEnv(customEnv?: Record<string, string | undefined>): Record<string, string | undefined> {
  if (customEnv) return customEnv;
  const fallback = readRepoEnvFallback();
  const pick = (key: string, ...aliases: string[]): string | undefined => {
    for (const k of [key, ...aliases]) {
      const v = process.env[k];
      if (v !== undefined && v.trim() !== '') return v.trim();
    }
    for (const k of [key, ...aliases]) {
      const v = fallback[k];
      if (v !== undefined && v.trim() !== '') return v.trim();
    }
    return undefined;
  };

  const pgUser = pick('POSTGRES_USER') || 'speakai';
  const pgPass = pick('POSTGRES_PASSWORD') || 'speakai_pg_2026';
  const pgHost = pick('POSTGRES_HOST') || '127.0.0.1';
  const pgPort = pick('POSTGRES_PORT') || '5432';
  const pgDb = pick('POSTGRES_DB') || 'speakai';

  const databaseUrl =
    pick('DATABASE_URL') ||
    `postgresql://${encodeURIComponent(pgUser)}:${encodeURIComponent(pgPass)}@${pgHost}:${pgPort}/${pgDb}`;

  const repoRoot = resolveRepoRoot();
  return {
    ...fallback,
    ...process.env,
    DATABASE_URL: databaseUrl,
    JWT_SECRET: pick('JWT_SECRET') || 'speakai_jwt_secret_key_2026_local',
    ADMIN_EMAIL: pick('ADMIN_EMAIL') || 'admin@speakai.local',
    ADMIN_PASSWORD: pick('ADMIN_PASSWORD') || 'Admin@123456',
    ADMIN_NAME: pick('ADMIN_NAME') || 'Quản trị viên Hệ thống',
    MEDIA_ROOT: pick('MEDIA_ROOT') || path.join(repoRoot, 'uploads', 'media'),
    SPEAKAI_AUDIO_TEMP_DIR:
      pick('SPEAKAI_AUDIO_TEMP_DIR') || path.join(os.tmpdir(), 'SpeakAI_Audio'),
    NGINX_ACCEL_MEDIA: pick('NGINX_ACCEL_MEDIA') || 'false',
    INTERNAL_SPEAKAI_API_URL:
      (pick('INTERNAL_SPEAKAI_API_URL', 'SPEAKAI_API_URL') || 'http://127.0.0.1:8000').replace(/\/+$/, ''),
    SPEAKAI_PUBLIC_API_URL:
      (pick('NEXT_PUBLIC_SPEAKAI_API_URL', 'SPEAKAI_PUBLIC_API_URL') || '/gpu').replace(/\/+$/, ''),
    LLM_API_KEY: pick('LLM_API_KEY', 'DEEPSEEK_API_KEY', 'SPEAKAI_LLM_API_KEY'),
    DEFAULT_LLM_ENDPOINT:
      pick('DEFAULT_LLM_ENDPOINT', 'NEXT_PUBLIC_DEFAULT_LLM_ENDPOINT') ||
      'https://api.deepseek.com/chat/completions',
    DEFAULT_LLM_MODEL:
      pick('DEFAULT_LLM_MODEL', 'NEXT_PUBLIC_DEFAULT_LLM_MODEL') || 'deepseek-flash',
    COOKIE_SECURE: pick('COOKIE_SECURE') || 'false',
    PG_POOL_MAX: pick('PG_POOL_MAX') || '20',
    PG_STATEMENT_TIMEOUT_MS: pick('PG_STATEMENT_TIMEOUT_MS') || '30000',
  };
}
