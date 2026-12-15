"""Idempotent CLI migration runner to seed initial ASR correction pairs into local Qdrant RAG."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description="Seed initial ASR correction pairs into Qdrant RAG.")
    parser.add_argument(
        "--seed-file",
        type=Path,
        default=None,
        help="Path to seed JSON file (defaults to db/migrations/002_qdrant_asr_rag_seed.json)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Upsert seed records even if Qdrant collection already has points",
    )
    parser.add_argument(
        "--if-empty",
        action="store_true",
        help="Seed only when collection does not exist or has 0 points (default behavior)",
    )
    args = parser.parse_args()

    from env_config import load_project_env
    from infer.rag_store import DEFAULT_RAG_SEED_PATH, AsrCorrectionRagStore

    load_project_env()
    store = AsrCorrectionRagStore(timeout_sec=15.0)
    seed_path = args.seed_file or DEFAULT_RAG_SEED_PATH
    if not store.enabled:
        print("[Qdrant Seed] ASR_RAG_ENABLED=false -> skipped.")
        return 0

    if not seed_path.is_file():
        print(f"[Qdrant Seed] Seed file not found ({seed_path}) -> skipped.")
        return 0

    if_empty = not args.force
    seeded = store.seed_from_file(seed_path, if_empty=if_empty)
    status = store.health_status()
    if seeded > 0:
        print(
            f"[Qdrant Seed] Seeded {seeded} initial ASR correction pairs into "
            f"'{store.collection}' (points={status.get('points_count')})."
        )
    elif status.get("connected"):
        print(
            f"[Qdrant Seed] Collection '{store.collection}' already populated "
            f"(points={status.get('points_count')}) -> skipped."
        )
    else:
        print(f"[Qdrant Seed] Skipped ({status.get('reason') or store._disabled_reason or 'unavailable'}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
