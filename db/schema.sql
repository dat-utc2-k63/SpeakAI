-- ==============================================================================
-- SpeakAI Web Platform - Pure PostgreSQL 16 Schema (Zero Supabase Dependencies)
-- Idempotent: Safe to run multiple times on PostgreSQL initialization or upgrade.
-- ==============================================================================

create extension if not exists "pgcrypto";

create schema if not exists private;

-- ==============================================================================
-- 1. USERS, CREDENTIALS & CORE SETTINGS
-- ==============================================================================

-- 1.1. profiles (Admin, Teacher, Student profile + voice embedding + enrollment)
create table if not exists public.profiles (
  id uuid primary key default gen_random_uuid(),
  role text not null default 'student' check (role in ('admin', 'teacher', 'student')),
  status text not null default 'active' check (status in ('pending', 'active', 'suspended')),
  full_name text not null,
  email text not null,
  phone text,
  voice_sample_url text,
  voice_embeddings jsonb,
  voice_enrolled boolean not null default false,
  teacher_id uuid references public.profiles(id) on delete set null,
  student_code text,
  date_of_birth date,
  entry_level text check (entry_level is null or entry_level in ('beginner', 'intermediate', 'advanced')),
  target_band numeric(3,1) check (target_band is null or (target_band >= 1.0 and target_band <= 9.0)),
  guardian_name text,
  guardian_phone text,
  enrolled_at timestamp with time zone not null default timezone('utc'::text, now()),
  enrollment_note text,
  created_at timestamp with time zone not null default timezone('utc'::text, now())
);

create unique index if not exists idx_profiles_email_lower_unique
  on public.profiles (lower(email));

create unique index if not exists idx_profiles_student_code_unique
  on public.profiles (lower(student_code))
  where student_code is not null;

-- 1.2. user_credentials (Isolated password hash table so SELECT * FROM profiles never exposes hashes)
create table if not exists public.user_credentials (
  user_id uuid primary key references public.profiles(id) on delete cascade,
  password_hash text not null,
  updated_at timestamp with time zone not null default timezone('utc'::text, now())
);

-- 1.3. global_settings (GPU Backend URL & LLM API configuration)
create table if not exists public.global_settings (
  id integer primary key default 1,
  api_url text not null default '/gpu',
  llm_api_key text,
  llm_api_url text default 'https://api.deepseek.com/chat/completions',
  llm_model text default 'deepseek-flash',
  updated_at timestamp with time zone default timezone('utc'::text, now())
);

insert into public.global_settings (id, api_url, llm_api_url, llm_model)
values (1, '/gpu', 'https://api.deepseek.com/chat/completions', 'deepseek-flash')
on conflict (id) do nothing;

-- ==============================================================================
-- 2. CLASSROOM MANAGEMENT & CURRICULUM TABLES
-- ==============================================================================

-- 2.1. classes
create table if not exists public.classes (
  id uuid primary key default gen_random_uuid(),
  name text not null,
  code text not null unique,
  description text,
  course_type text not null default 'ielts' check (course_type in ('general', 'vstep', 'toeic', 'ielts')),
  target_band numeric(3,1) check (target_band is null or (target_band >= 1.0 and target_band <= 9.0)),
  schedule_text text,
  status text not null default 'active' check (status in ('active', 'completed', 'archived')),
  start_date date,
  end_date date,
  created_by uuid references public.profiles(id) on delete set null,
  created_at timestamp with time zone not null default timezone('utc'::text, now())
);

-- 2.2. class_members
create table if not exists public.class_members (
  id uuid primary key default gen_random_uuid(),
  class_id uuid not null references public.classes(id) on delete cascade,
  user_id uuid not null references public.profiles(id) on delete cascade,
  member_role text not null default 'student' check (member_role in ('lead_teacher', 'assistant', 'student')),
  status text not null default 'active' check (status in ('active', 'completed', 'dropped')),
  joined_at timestamp with time zone not null default timezone('utc'::text, now()),
  unique (class_id, user_id)
);

-- 2.3. lessons
create table if not exists public.lessons (
  id uuid primary key default gen_random_uuid(),
  class_id uuid not null references public.classes(id) on delete cascade,
  lesson_no integer not null default 1 check (lesson_no >= 1),
  title text not null,
  scheduled_at timestamp with time zone,
  summary_notes text,
  status text not null default 'planned' check (status in ('planned', 'completed', 'cancelled')),
  created_by uuid references public.profiles(id) on delete set null,
  created_at timestamp with time zone not null default timezone('utc'::text, now())
);

-- 2.4. lesson_attendance
create table if not exists public.lesson_attendance (
  id uuid primary key default gen_random_uuid(),
  lesson_id uuid not null references public.lessons(id) on delete cascade,
  student_id uuid not null references public.profiles(id) on delete cascade,
  status text not null default 'present' check (status in ('present', 'absent', 'late', 'excused')),
  note text,
  marked_by uuid references public.profiles(id) on delete set null,
  updated_at timestamp with time zone not null default timezone('utc'::text, now()),
  unique (lesson_id, student_id)
);

-- ==============================================================================
-- 3. QUESTION BANK, ASSIGNMENTS, PRACTICE & ASSESSMENTS
-- ==============================================================================

-- 3.1. question_sets
create table if not exists public.question_sets (
  id uuid primary key default gen_random_uuid(),
  teacher_id uuid not null references public.profiles(id) on delete cascade,
  title text not null,
  description text,
  level text not null default 'intermediate' check (level in ('beginner', 'intermediate', 'advanced')),
  exam_type text not null default 'general' check (exam_type in ('general', 'vstep', 'toeic', 'ielts')),
  time_limit integer not null default 0,
  is_published boolean not null default false,
  allowed_teacher_ids uuid[] not null default '{}',
  created_at timestamp with time zone not null default timezone('utc'::text, now())
);

-- 3.2. questions
create table if not exists public.questions (
  id uuid primary key default gen_random_uuid(),
  set_id uuid not null references public.question_sets(id) on delete cascade,
  order_num integer not null default 1,
  part_title text,
  question_text text not null,
  reference_text text,
  hint text,
  prep_time integer not null default 15,
  response_time integer not null default 45,
  task_type text not null default 'short_qa',
  image_url text,
  created_at timestamp with time zone not null default timezone('utc'::text, now())
);

-- 3.3. assignments
create table if not exists public.assignments (
  id uuid primary key default gen_random_uuid(),
  class_id uuid not null references public.classes(id) on delete cascade,
  lesson_id uuid references public.lessons(id) on delete set null,
  set_id uuid not null references public.question_sets(id) on delete cascade,
  title text not null,
  instructions text,
  mode text not null default 'practice' check (mode in ('practice', 'exam')),
  due_at timestamp with time zone,
  max_attempts integer not null default 0 check (max_attempts >= 0),
  min_band_target numeric(3,1) check (min_band_target is null or (min_band_target >= 1.0 and min_band_target <= 9.0)),
  assigned_by uuid references public.profiles(id) on delete set null,
  created_at timestamp with time zone not null default timezone('utc'::text, now())
);

-- 3.4. practice_sessions
create table if not exists public.practice_sessions (
  id uuid primary key default gen_random_uuid(),
  student_id uuid not null references public.profiles(id) on delete cascade,
  set_id uuid not null references public.question_sets(id) on delete cascade,
  assignment_id uuid references public.assignments(id) on delete set null,
  class_id uuid references public.classes(id) on delete set null,
  is_late boolean not null default false,
  mode text not null default 'practice' check (mode in ('practice', 'exam')),
  status text not null default 'in_progress' check (status in ('in_progress', 'completed', 'reviewed')),
  score_total double precision,
  score_accuracy double precision,
  score_fluency double precision,
  score_prosodic double precision,
  score_grammar double precision,
  score_context double precision,
  score_lexical double precision,
  exam_band text,
  teacher_comment text,
  reviewed_by uuid references public.profiles(id) on delete set null,
  reviewed_at timestamp with time zone,
  started_at timestamp with time zone not null default timezone('utc'::text, now()),
  completed_at timestamp with time zone
);

-- 3.5. practice_answers
create table if not exists public.practice_answers (
  id uuid primary key default gen_random_uuid(),
  session_id uuid not null references public.practice_sessions(id) on delete cascade,
  question_id uuid not null references public.questions(id) on delete cascade,
  audio_url text,
  transcript text,
  score_total double precision,
  score_accuracy double precision,
  score_fluency double precision,
  score_prosodic double precision,
  score_grammar double precision,
  score_context double precision,
  score_lexical double precision,
  result_json jsonb,
  created_at timestamp with time zone not null default timezone('utc'::text, now()),
  unique (session_id, question_id)
);

-- 3.6. assessments (1-on-1 Teacher-Student Two-Speaker Diarization)
create table if not exists public.assessments (
  id uuid primary key default gen_random_uuid(),
  teacher_id uuid references public.profiles(id) on delete set null,
  student_id uuid references public.profiles(id) on delete cascade,
  class_id uuid references public.classes(id) on delete set null,
  lesson_id uuid references public.lessons(id) on delete set null,
  audio_url text,
  status text not null default 'pending',
  score_total double precision,
  score_accuracy double precision,
  score_fluency double precision,
  score_prosodic double precision,
  score_grammar double precision,
  score_context double precision,
  score_lexical double precision,
  result_json jsonb,
  llm_feedback text,
  teacher_note text,
  saved boolean not null default false,
  created_at timestamp with time zone not null default timezone('utc'::text, now())
);

-- 3.7. classroom_analyses (Classroom EN/VI Language Timeline)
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

-- ==============================================================================
-- 4. INTEGRITY FUNCTIONS & TRIGGERS
-- ==============================================================================

create or replace function private.protect_practice_sessions_write()
returns trigger
language plpgsql
set search_path = ''
as $$
declare
  v_asg public.assignments%rowtype;
  v_used_attempts integer;
begin
  if current_setting('app.bypass_session_lock', true) = 'true' then
    return new;
  end if;

  if tg_op = 'INSERT' then
    if new.assignment_id is not null then
      select * into v_asg from public.assignments where id = new.assignment_id;
      if not found then
        raise exception 'Bài tập được giao không tồn tại.';
      end if;

      if not exists (
        select 1
        from public.class_members cm
        join public.profiles p on p.id = cm.user_id
        where cm.class_id = v_asg.class_id
          and cm.user_id = new.student_id
          and cm.member_role = 'student'
          and cm.status = 'active'
          and p.status = 'active'
      ) then
        raise exception 'Bạn không phải học viên đang theo học lớp của bài tập này.';
      end if;

      new.class_id := v_asg.class_id;
      new.set_id := v_asg.set_id;
      new.mode := v_asg.mode;

      if v_asg.max_attempts > 0 then
        select count(*) into v_used_attempts
        from public.practice_sessions ps
        where ps.assignment_id = v_asg.id
          and ps.student_id = new.student_id
          and ps.status in ('completed', 'reviewed');

        if v_used_attempts >= v_asg.max_attempts then
          raise exception 'Bạn đã dùng hết %/% lượt làm cho bài tập này.', v_used_attempts, v_asg.max_attempts;
        end if;
      end if;

      new.is_late := (v_asg.due_at is not null and timezone('utc'::text, now()) > v_asg.due_at);
    end if;
    return new;
  end if;

  if tg_op = 'UPDATE' then
    if old.status <> 'in_progress' then
      raise exception 'Bài làm đã hoàn thành, không thể chỉnh sửa điểm số hoặc trạng thái.';
    end if;
    if new.status not in ('in_progress', 'completed') then
      raise exception 'Không được phép chuyển trạng thái bài làm sang "%".', new.status;
    end if;
    new.teacher_comment := old.teacher_comment;
    new.reviewed_by := old.reviewed_by;
    new.reviewed_at := old.reviewed_at;
    new.assignment_id := old.assignment_id;
    new.class_id := old.class_id;

    if new.status = 'completed' and old.assignment_id is not null then
      select * into v_asg from public.assignments where id = old.assignment_id;
      if found and v_asg.due_at is not null then
        new.is_late := (coalesce(new.completed_at, timezone('utc'::text, now())) > v_asg.due_at);
      end if;
    end if;
  end if;

  return new;
end;
$$;

drop trigger if exists trg_protect_practice_sessions_write on public.practice_sessions;
create trigger trg_protect_practice_sessions_write
before insert or update on public.practice_sessions
for each row execute function private.protect_practice_sessions_write();

create or replace function public.clone_question_set(p_source_set_id uuid, p_target_teacher_id uuid)
returns uuid
language plpgsql
set search_path = ''
as $$
declare
  v_src public.question_sets%rowtype;
  v_new_id uuid;
begin
  select * into v_src from public.question_sets where id = p_source_set_id;
  if not found then
    raise exception 'Không tìm thấy bộ đề nguồn.';
  end if;

  insert into public.question_sets (
    teacher_id, title, description, level, exam_type, time_limit, is_published, allowed_teacher_ids
  )
  values (
    p_target_teacher_id,
    v_src.title || ' (Bản sao)',
    v_src.description,
    v_src.level,
    v_src.exam_type,
    v_src.time_limit,
    false,
    '{}'
  )
  returning id into v_new_id;

  insert into public.questions (
    set_id, order_num, part_title, question_text, reference_text, hint,
    prep_time, response_time, task_type, image_url
  )
  select
    v_new_id, q.order_num, q.part_title, q.question_text, q.reference_text, q.hint,
    q.prep_time, q.response_time, q.task_type, q.image_url
  from public.questions q
  where q.set_id = p_source_set_id
  order by q.order_num asc;

  return v_new_id;
end;
$$;

-- ==============================================================================
-- 5. PERFORMANCE INDEXES
-- ==============================================================================
create index if not exists idx_profiles_role on public.profiles(role);
create index if not exists idx_profiles_status on public.profiles(status);
create index if not exists idx_profiles_role_status on public.profiles(role, status);
create index if not exists idx_profiles_email on public.profiles(email);
create index if not exists idx_profiles_teacher_id on public.profiles(teacher_id);

create index if not exists idx_assessments_student_id on public.assessments(student_id);
create index if not exists idx_assessments_teacher_id on public.assessments(teacher_id);
create index if not exists idx_assessments_teacher_saved on public.assessments(teacher_id, saved);
create index if not exists idx_assessments_student_saved on public.assessments(student_id, saved);
create index if not exists idx_assessments_created_at on public.assessments(created_at desc);
create index if not exists idx_assessments_class_created on public.assessments(class_id, created_at desc);
create index if not exists idx_assessments_lesson on public.assessments(lesson_id);

create index if not exists idx_question_sets_teacher_id on public.question_sets(teacher_id);
create index if not exists idx_question_sets_published on public.question_sets(is_published);
create index if not exists idx_question_sets_exam_type on public.question_sets(exam_type);
create index if not exists idx_question_sets_level on public.question_sets(level);
create index if not exists idx_question_sets_allowed_teachers on public.question_sets using gin (allowed_teacher_ids);

create index if not exists idx_questions_set_id on public.questions(set_id);
create index if not exists idx_questions_order on public.questions(set_id, order_num);

create index if not exists idx_practice_sessions_student on public.practice_sessions(student_id);
create index if not exists idx_practice_sessions_student_status on public.practice_sessions(student_id, status);
create index if not exists idx_practice_sessions_set on public.practice_sessions(set_id);
create index if not exists idx_practice_sessions_mode on public.practice_sessions(mode);
create index if not exists idx_practice_sessions_status on public.practice_sessions(status);
create index if not exists idx_practice_sessions_reviewed_by on public.practice_sessions(reviewed_by);
create index if not exists idx_practice_sessions_assignment_student on public.practice_sessions(assignment_id, student_id, status);
create index if not exists idx_practice_sessions_class_status on public.practice_sessions(class_id, status);

create index if not exists idx_practice_answers_session on public.practice_answers(session_id);
create index if not exists idx_practice_answers_question on public.practice_answers(question_id);

create index if not exists idx_classes_status on public.classes(status);
create index if not exists idx_classes_course_type on public.classes(course_type);
create index if not exists idx_classes_created_at on public.classes(created_at desc);

create index if not exists idx_class_members_class_role_status on public.class_members(class_id, member_role, status);
create index if not exists idx_class_members_user_status on public.class_members(user_id, status);

create index if not exists idx_lessons_class_scheduled on public.lessons(class_id, scheduled_at desc, lesson_no desc);
create index if not exists idx_lessons_created_by on public.lessons(created_by);

create index if not exists idx_lesson_attendance_lesson on public.lesson_attendance(lesson_id);
create index if not exists idx_lesson_attendance_student on public.lesson_attendance(student_id);
create index if not exists idx_lesson_attendance_marked_by on public.lesson_attendance(marked_by);

create index if not exists idx_assignments_class_due on public.assignments(class_id, due_at desc);
create index if not exists idx_assignments_set_id on public.assignments(set_id);
create index if not exists idx_assignments_lesson_id on public.assignments(lesson_id);
create index if not exists idx_assignments_assigned_by on public.assignments(assigned_by);

create index if not exists idx_classes_created_by on public.classes(created_by);

create index if not exists idx_practice_sessions_completed_at
  on public.practice_sessions(completed_at desc)
  where status in ('completed', 'reviewed');

create index if not exists idx_profiles_pending_teachers
  on public.profiles(created_at desc)
  where role = 'teacher' and status = 'pending';

create index if not exists idx_assessments_saved_created
  on public.assessments(created_at desc)
  where saved = true;

create index if not exists idx_classroom_analyses_class_created on public.classroom_analyses(class_id, created_at desc);
create index if not exists idx_classroom_analyses_teacher_created on public.classroom_analyses(teacher_id, created_at desc);
create index if not exists idx_classroom_analyses_lesson on public.classroom_analyses(lesson_id);
