-- Idempotent sync migration: classroom analyses table, assessment class/lesson links,
-- and legacy LLM settings (revidapi / deepseek-v4.1-flash) -> official DeepSeek Flash.

create table if not exists public.classroom_analyses (
  id uuid primary key default gen_random_uuid(),
  class_id uuid references public.classes(id) on delete set null,
  lesson_id uuid references public.lessons(id) on delete set null,
  teacher_id uuid references public.profiles(id) on delete set null,
  file_name text not null,
  en_percent double precision not null default 0,
  vi_percent double precision not null default 0,
  en_time_percent double precision,
  vi_time_percent double precision,
  speech_ratio_percent double precision,
  total_audio_sec double precision,
  total_words integer not null default 0,
  result_json jsonb,
  created_at timestamp with time zone not null default timezone('utc'::text, now())
);

create index if not exists idx_classroom_analyses_class_created on public.classroom_analyses(class_id, created_at desc);
create index if not exists idx_classroom_analyses_teacher_created on public.classroom_analyses(teacher_id, created_at desc);
create index if not exists idx_classroom_analyses_lesson on public.classroom_analyses(lesson_id);

alter table public.assessments add column if not exists class_id uuid references public.classes(id) on delete set null;
alter table public.assessments add column if not exists lesson_id uuid references public.lessons(id) on delete set null;
create index if not exists idx_assessments_class_created on public.assessments(class_id, created_at desc);
create index if not exists idx_assessments_lesson on public.assessments(lesson_id);

update public.global_settings
set llm_api_url = 'https://api.deepseek.com/chat/completions',
    llm_model = 'deepseek-flash',
    updated_at = timezone('utc'::text, now())
where id = 1
  and (
    coalesce(llm_api_url, '') ilike '%revidapi%'
    or coalesce(llm_model, '') ilike 'deepseek-v4.1-flash'
  );
