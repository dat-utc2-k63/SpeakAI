"""Export saved 1-1 assessment turns directly from `public.assessments` for Whisper fine-tuning.

No separate dataset table or duplicate media storage is required: every saved
assessment (`saved = true`) already stores its turn WAV clips and final
(post-review/post-edit) transcripts inside `result_json.dialogue.turns`.

Produces:
  <out_dir>/audio/<assessment_id>_turn_<idx><ext>
  <out_dir>/full_audio/<assessment_id><ext>          (when --include-full-audio)
  <out_dir>/metadata.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any, Optional
from urllib.parse import unquote

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import env_config


def _resolve_media_url_to_path(audio_url: str, media_base: Path) -> Optional[Path]:
    """Map `/api/media/<seg1>/<seg2>/...` safely onto `<media_base>/...`."""
    raw = str(audio_url or "").strip()
    if not raw.startswith("/api/media/"):
        return None
    rel = raw[len("/api/media/"):].split("?", 1)[0]
    parts = [unquote(p) for p in rel.split("/") if p]
    if not parts or any(p in (".", "..") or "/" in p or "\\" in p or "\x00" in p for p in parts):
        return None
    base_resolved = media_base.resolve()
    target = base_resolved.joinpath(*parts).resolve()
    if base_resolved not in target.parents:
        return None
    return target


def export_asr_training_samples(
    out_dir: str | Path,
    *,
    database_url: Optional[str] = None,
    media_root: Optional[str | Path] = None,
    role: str = "all",
    reviewed_only: bool = False,
    only_edited: bool = False,
    from_date: Optional[str] = None,
    to_date: Optional[str] = None,
    include_full_audio: bool = False,
    min_duration: float = 0.3,
    max_duration: float = 30.0,
    hardlink: bool = False,
) -> dict[str, Any]:
    """Query saved `public.assessments` turns and write `<out_dir>/metadata.jsonl` + audio files."""
    import psycopg
    from psycopg.rows import dict_row

    db_url = (database_url if database_url is not None else env_config.get_database_url()).strip()
    if not db_url:
        raise RuntimeError("DATABASE_URL is not configured.")

    media_base = Path(media_root) if media_root is not None else env_config.get_media_root()
    out_path = Path(out_dir)
    audio_out_dir = out_path / "audio"
    audio_out_dir.mkdir(parents=True, exist_ok=True)
    full_audio_out_dir = out_path / "full_audio"
    manifest_path = out_path / "metadata.jsonl"

    clauses = [
        "coalesce(trim(turn->>'transcript'), '') <> ''",
        "coalesce(trim(turn->>'audio'), '') LIKE '/api/media/%%'",
        "((CASE WHEN coalesce(turn->>'duration_sec', '') ~ '^[0-9]+(\\.[0-9]+)?$' THEN (turn->>'duration_sec')::double precision ELSE 0 END) >= %s "
        "AND ((CASE WHEN coalesce(turn->>'duration_sec', '') ~ '^[0-9]+(\\.[0-9]+)?$' THEN (turn->>'duration_sec')::double precision ELSE 0 END) <= %s "
        "OR (CASE WHEN coalesce(turn->>'duration_sec', '') ~ '^[0-9]+(\\.[0-9]+)?$' THEN (turn->>'duration_sec')::double precision ELSE 0 END) = 0))",
    ]
    params: list[Any] = [float(min_duration), float(max_duration)]

    if role in ("student", "teacher"):
        clauses.append("lower(coalesce(turn->>'role', 'student')) = %s")
        params.append(role)
    if reviewed_only:
        clauses.append("coalesce((a.result_json->>'transcript_reviewed')::boolean, false) = true")
    if only_edited:
        clauses.append("coalesce((turn->>'was_edited')::boolean, false) = true")
    if from_date:
        clauses.append("a.created_at >= %s::date")
        params.append(from_date)
    if to_date:
        clauses.append("a.created_at < (%s::date + interval '1 day')")
        params.append(to_date)

    where_sql = " AND ".join(clauses)
    query_sql = f"""
        SELECT
            a.id::text AS assessment_id,
            a.result_json->>'title' AS assessment_title,
            a.audio_url AS full_audio_url,
            a.created_at,
            s.full_name AS student_name,
            turn_ord::int AS turn_index,
            lower(coalesce(turn->>'role', 'student')) AS role,
            coalesce(turn->>'teacher_prompt', '') AS teacher_prompt,
            coalesce(turn->>'asr_before', turn->>'transcript', '') AS asr_before,
            coalesce(turn->>'transcript', '') AS human_after,
            coalesce((turn->>'was_edited')::boolean, false) AS was_edited,
            coalesce((a.result_json->>'transcript_reviewed')::boolean, false) AS transcript_reviewed,
            turn->>'audio' AS audio_url,
            CASE
                WHEN coalesce(turn->>'duration_sec', '') ~ '^[0-9]+(\\.[0-9]+)?$'
                THEN (turn->>'duration_sec')::double precision
                ELSE 0
            END AS duration_sec
        FROM public.assessments a
        CROSS JOIN LATERAL jsonb_array_elements(
            coalesce(a.result_json->'dialogue'->'turns', '[]'::jsonb)
        ) WITH ORDINALITY AS t(turn, turn_ord)
        LEFT JOIN public.profiles s ON s.id = a.student_id
        WHERE a.saved = true AND {where_sql}
        ORDER BY a.created_at ASC, turn_ord ASC
    """

    exported_count = 0
    skipped_missing = 0
    copied_full_audio: dict[str, str] = {}

    def _materialize(src: Path, dst: Path) -> None:
        if dst.exists():
            dst.unlink()
        if hardlink:
            os.link(src, dst)
        else:
            shutil.copy2(src, dst)

    with psycopg.connect(db_url, connect_timeout=10, row_factory=dict_row) as conn:
        with conn.cursor() as cur:
            cur.execute(query_sql, params)
            rows = cur.fetchall()

    with manifest_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            assessment_id = str(row["assessment_id"])
            turn_index = int(row.get("turn_index") or 1)
            src_audio = _resolve_media_url_to_path(str(row.get("audio_url") or ""), media_base)
            if src_audio is None or not src_audio.is_file():
                skipped_missing += 1
                continue

            ext = src_audio.suffix.lower() or ".wav"
            dst_name = f"{assessment_id}_turn_{turn_index:03d}{ext}"
            _materialize(src_audio, audio_out_dir / dst_name)

            full_audio_rel: Optional[str] = None
            if include_full_audio and row.get("full_audio_url"):
                if assessment_id in copied_full_audio:
                    full_audio_rel = copied_full_audio[assessment_id]
                else:
                    src_full = _resolve_media_url_to_path(str(row["full_audio_url"]), media_base)
                    if src_full is not None and src_full.is_file():
                        full_audio_out_dir.mkdir(parents=True, exist_ok=True)
                        f_ext = src_full.suffix.lower() or ".wav"
                        f_name = f"{assessment_id}{f_ext}"
                        _materialize(src_full, full_audio_out_dir / f_name)
                        full_audio_rel = f"full_audio/{f_name}"
                        copied_full_audio[assessment_id] = full_audio_rel

            created_val = row.get("created_at")
            created_str = created_val.isoformat() if hasattr(created_val, "isoformat") else str(created_val or "")
            record: dict[str, Any] = {
                "id": f"{assessment_id}#{turn_index}",
                "assessment_id": assessment_id,
                "turn_index": turn_index,
                "audio": f"audio/{dst_name}",
                "text": str(row.get("human_after") or "").strip(),
                "asr_before": str(row.get("asr_before") or "").strip(),
                "was_edited": bool(row.get("was_edited", False)),
                "transcript_reviewed": bool(row.get("transcript_reviewed", False)),
                "teacher_prompt": str(row.get("teacher_prompt") or "").strip(),
                "role": str(row.get("role") or "student"),
                "student_name": row.get("student_name"),
                "duration_sec": float(row.get("duration_sec") or 0.0),
                "created_at": created_str,
            }
            if full_audio_rel:
                record["full_audio"] = full_audio_rel

            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            exported_count += 1

    return {
        "exported": exported_count,
        "full_audio_exported": len(copied_full_audio),
        "skipped_missing": skipped_missing,
        "out_dir": str(out_path),
        "manifest": str(manifest_path),
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export saved 1-1 assessment audio + transcripts for Whisper fine-tuning."
    )
    parser.add_argument("--out-dir", required=True, help="Destination directory for metadata.jsonl and audio/")
    parser.add_argument("--role", choices=("all", "student", "teacher"), default="all", help="Filter speaker role")
    parser.add_argument("--reviewed-only", action="store_true", help="Only assessments confirmed in Stage 1 review")
    parser.add_argument("--only-edited", action="store_true", help="Export only turns edited by teachers")
    parser.add_argument("--from-date", default=None, help="Filter created_at >= YYYY-MM-DD")
    parser.add_argument("--to-date", default=None, help="Filter created_at <= YYYY-MM-DD")
    parser.add_argument("--include-full-audio", action="store_true", help="Also copy full conversation audio files")
    parser.add_argument("--min-duration", type=float, default=0.3, help="Minimum clip duration in seconds")
    parser.add_argument("--max-duration", type=float, default=30.0, help="Maximum clip duration in seconds")
    parser.add_argument("--media-root", default=None, help="Override MEDIA_ROOT directory")
    parser.add_argument("--link", action="store_true", help="Hardlink audio files instead of copying")
    args = parser.parse_args(argv)

    summary = export_asr_training_samples(
        args.out_dir,
        media_root=args.media_root,
        role=args.role,
        reviewed_only=args.reviewed_only,
        only_edited=args.only_edited,
        from_date=args.from_date,
        to_date=args.to_date,
        include_full_audio=args.include_full_audio,
        min_duration=args.min_duration,
        max_duration=args.max_duration,
        hardlink=args.link,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
