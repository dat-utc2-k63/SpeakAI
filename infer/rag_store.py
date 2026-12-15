"""Local Qdrant + CPU fastembed RAG store for human-verified ASR corrections.

Designed for bare-metal VPS runtime (`127.0.0.1:6333`), with lazy-only imports of
`qdrant_client` and `fastembed` so local dev/testing without those packages
degrades cleanly to a zero-overhead no-op.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import re
import threading
import uuid
from typing import Any, Dict, List, Optional, Union

logger = logging.getLogger("asrec.rag")

DEFAULT_RAG_SEED_PATH = Path(__file__).resolve().parent.parent / "db" / "migrations" / "002_qdrant_asr_rag_seed.json"

_STORE_LOCK = threading.Lock()
_RAG_STORE: Optional["AsrCorrectionRagStore"] = None


def normalize_for_compare(text: str) -> str:
    """Normalize text for deterministic comparison across case, whitespace, and punctuation."""
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def _normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def _normalize_role(role: Any) -> str:
    r = str(role or "student").strip().lower()
    if r in ("t", "teacher", "interviewer", "examiner"):
        return "teacher"
    return "student"


def is_meaningful_edit(before: str, after: str) -> bool:
    """Return True only when human edit changes lexical/phonetic content beyond casing/punctuation."""
    b_clean = _normalize_whitespace(before)
    a_clean = _normalize_whitespace(after)
    if not b_clean or not a_clean:
        return False
    if len(a_clean.split()) > 120:
        return False
    return normalize_for_compare(b_clean) != normalize_for_compare(a_clean)


def build_query_text(asr_before: str, teacher_prompt: str = "", role: str = "student") -> str:
    """Format turn + preceding teacher question into an embedding query string."""
    asr_clean = _normalize_whitespace(asr_before)
    tp_clean = _normalize_whitespace(teacher_prompt)
    role_norm = _normalize_role(role)
    if tp_clean:
        return f"Q: {tp_clean} | {role_norm}: {asr_clean}"
    return f"{role_norm}: {asr_clean}"


def make_point_id(asr_before: str, teacher_prompt: str = "", role: str = "student") -> str:
    """Deterministic UUID5 point ID so identical context + ASR text updates in place."""
    key = f"speakai:asr_rag:{_normalize_role(role)}:{normalize_for_compare(teacher_prompt)}:{normalize_for_compare(asr_before)}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))


def format_rag_hints_block(hints: List[Dict[str, Any]]) -> str:
    """Format retrieved past corrections into a compact prompt block."""
    if not hints:
        return ""
    lines = ["[RAG_HINTS]"]
    for h in hints:
        before = _normalize_whitespace(str(h.get("asr_before") or ""))
        after = _normalize_whitespace(str(h.get("human_after") or ""))
        if not before or not after:
            continue
        tp = _normalize_whitespace(str(h.get("teacher_prompt") or ""))
        if tp:
            lines.append(f'Q: {tp} | ASR: "{before}" -> "{after}"')
        else:
            lines.append(f'ASR: "{before}" -> "{after}"')
    return "\n".join(lines) if len(lines) > 1 else ""


class AsrCorrectionRagStore:
    """Thread-safe wrapper around local Qdrant collection + fastembed CPU embeddings."""

    def __init__(
        self,
        url: Optional[str] = None,
        collection: Optional[str] = None,
        embed_model: Optional[str] = None,
        enabled: Optional[bool] = None,
        timeout_sec: float = 1.5,
        client: Any = None,
        embedder: Any = None,
    ):
        try:
            import env_config

            default_url = env_config.get_qdrant_url()
            default_collection = env_config.get_qdrant_collection()
            default_model = env_config.get_qdrant_embed_model()
            default_enabled = env_config.is_asr_rag_enabled()
        except Exception:
            default_url = "http://127.0.0.1:6333"
            default_collection = "speakai_asr_corrections"
            default_model = "BAAI/bge-small-en-v1.5"
            default_enabled = True

        self.url = (url or default_url).strip().rstrip("/")
        self.collection = (collection or default_collection).strip()
        self.embed_model = (embed_model or default_model).strip()
        self.enabled = default_enabled if enabled is None else bool(enabled)
        self.timeout_sec = max(0.3, float(timeout_sec))

        self._client = client
        self._embedder = embedder
        self._lock = threading.Lock()
        self._collection_ready = False
        self._disabled_reason: Optional[str] = None if self.enabled else "disabled_by_config"

    def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self.enabled:
            return None
        with self._lock:
            if self._client is not None:
                return self._client
            try:
                from qdrant_client import QdrantClient

                self._client = QdrantClient(url=self.url, timeout=self.timeout_sec)
                self._disabled_reason = None
                return self._client
            except ImportError as exc:
                self._disabled_reason = f"qdrant_client_missing: {exc}"
                return None
            except Exception as exc:
                self._disabled_reason = f"qdrant_client_init_error: {exc}"
                logger.warning(f"[RAG] QdrantClient init notice ({self.url}): {exc}")
                return None

    def _ensure_embedder(self) -> Any:
        if self._embedder is not None:
            return self._embedder
        if not self.enabled:
            return None
        with self._lock:
            if self._embedder is not None:
                return self._embedder
            try:
                from fastembed import TextEmbedding

                n_threads = max(1, min(4, int(os.getenv("SPEAKAI_CPU_THREADS", "4") or 4)))
                try:
                    self._embedder = TextEmbedding(model_name=self.embed_model, threads=n_threads)
                except TypeError:
                    self._embedder = TextEmbedding(model_name=self.embed_model)
                self._disabled_reason = None
                return self._embedder
            except ImportError as exc:
                self._disabled_reason = f"fastembed_missing: {exc}"
                return None
            except Exception as exc:
                self._disabled_reason = f"fastembed_init_error: {exc}"
                logger.warning(f"[RAG] fastembed init notice ({self.embed_model}): {exc}")
                return None

    def _embed_texts(self, texts: List[str]) -> Optional[List[List[float]]]:
        if not texts:
            return []
        embedder = self._ensure_embedder()
        if embedder is None:
            return None
        try:
            raw_vecs = list(embedder.embed(texts))
            vectors: List[List[float]] = []
            for vec in raw_vecs:
                if hasattr(vec, "tolist"):
                    vectors.append([float(x) for x in vec.tolist()])
                else:
                    vectors.append([float(x) for x in vec])
            return vectors
        except Exception as exc:
            logger.warning(f"[RAG] Embedding notice: {exc}")
            return None

    def _ensure_collection(self, client: Any, vector_size: int) -> bool:
        if self._collection_ready:
            return True
        with self._lock:
            if self._collection_ready:
                return True
            try:
                exists = False
                if hasattr(client, "collection_exists"):
                    exists = bool(client.collection_exists(self.collection))
                elif hasattr(client, "get_collections"):
                    cols_resp = client.get_collections()
                    col_list = getattr(cols_resp, "collections", []) or []
                    exists = any(getattr(c, "name", None) == self.collection for c in col_list)

                if not exists:
                    try:
                        from qdrant_client.models import Distance, VectorParams

                        vectors_config: Any = VectorParams(size=vector_size, distance=Distance.COSINE)
                    except ImportError:
                        vectors_config = {"size": vector_size, "distance": "Cosine"}
                    client.create_collection(
                        collection_name=self.collection,
                        vectors_config=vectors_config,
                    )

                self._collection_ready = True
                return True
            except Exception as exc:
                logger.warning(f"[RAG] Collection ensure notice ({self.collection}): {exc}")
                return False

    def upsert_corrections(self, records: List[Dict[str, Any]]) -> int:
        """Persist meaningfully edited transcript pairs globally into Qdrant."""
        if not self.enabled or not records:
            return 0

        valid_records: List[Dict[str, str]] = []
        seen_ids: set[str] = set()
        for rec in records:
            before = _normalize_whitespace(str(rec.get("asr_before") or ""))
            after = _normalize_whitespace(str(rec.get("human_after") or ""))
            tp = _normalize_whitespace(str(rec.get("teacher_prompt") or ""))
            role = _normalize_role(rec.get("role", "student"))
            if not is_meaningful_edit(before, after):
                continue
            pid = make_point_id(before, tp, role)
            if pid in seen_ids:
                continue
            seen_ids.add(pid)
            valid_records.append({
                "id": pid,
                "asr_before": before,
                "human_after": after,
                "teacher_prompt": tp,
                "role": role,
            })

        if not valid_records:
            return 0

        client = self._ensure_client()
        if client is None:
            return 0

        texts = [
            build_query_text(r["asr_before"], r["teacher_prompt"], r["role"])
            for r in valid_records
        ]
        vectors = self._embed_texts(texts)
        if not vectors or len(vectors) != len(valid_records):
            return 0

        vector_size = len(vectors[0])
        if vector_size <= 0 or not self._ensure_collection(client, vector_size):
            return 0

        now_iso = datetime.now(timezone.utc).isoformat()
        try:
            from qdrant_client.models import PointStruct

            def _make_point(pid: str, vec: List[float], payload: Dict[str, Any]) -> Any:
                return PointStruct(id=pid, vector=vec, payload=payload)
        except ImportError:
            def _make_point(pid: str, vec: List[float], payload: Dict[str, Any]) -> Any:
                return {"id": pid, "vector": vec, "payload": payload}

        points = [
            _make_point(
                rec["id"],
                vec,
                {
                    "teacher_prompt": rec["teacher_prompt"],
                    "asr_before": rec["asr_before"],
                    "human_after": rec["human_after"],
                    "role": rec["role"],
                    "updated_at": now_iso,
                },
            )
            for rec, vec in zip(valid_records, vectors)
        ]

        try:
            client.upsert(collection_name=self.collection, points=points, wait=True)
            return len(points)
        except Exception as exc:
            logger.warning(f"[RAG] Qdrant upsert notice: {exc}")
            return 0

    def _existing_points_count(self, client: Any) -> int:
        """Return existing points count in target collection (0 if missing or unknown)."""
        try:
            if hasattr(client, "collection_exists") and not client.collection_exists(self.collection):
                return 0
            if hasattr(client, "count"):
                cnt_resp = client.count(collection_name=self.collection, exact=False)
                return int(getattr(cnt_resp, "count", 0) or 0)
            if hasattr(client, "get_collection"):
                col_info = client.get_collection(self.collection)
                return int(getattr(col_info, "points_count", 0) or 0)
        except Exception as exc:
            logger.warning(f"[RAG] points count notice: {exc}")
        return 0

    def seed_from_file(
        self,
        seed_path: Optional[Union[str, Path]] = None,
        *,
        if_empty: bool = True,
    ) -> int:
        """Idempotently seed initial ASR correction pairs from a migration JSON file."""
        if not self.enabled:
            return 0
        target_path = Path(seed_path) if seed_path is not None else DEFAULT_RAG_SEED_PATH
        if not target_path.is_file():
            return 0

        client = self._ensure_client()
        if client is None:
            return 0

        if if_empty and self._existing_points_count(client) > 0:
            return 0

        try:
            data = json.loads(target_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning(f"[RAG] Failed to parse seed file {target_path}: {exc}")
            return 0

        records = data.get("records") if isinstance(data, dict) else data
        if not isinstance(records, list) or not records:
            return 0
        return self.upsert_corrections([r for r in records if isinstance(r, dict)])

    def retrieve_for_turns(
        self,
        turns: List[Dict[str, Any]],
        *,
        top_k_per_turn: int = 2,
        max_hints: int = 6,
        min_score: float = 0.72,
    ) -> List[Dict[str, Any]]:
        """Retrieve Top-K globally stored human corrections semantically matching dialogue turns."""
        if not self.enabled or not turns or max_hints <= 0:
            return []

        client = self._ensure_client()
        if client is None:
            return []

        query_specs: List[str] = []
        last_teacher_q = ""
        for t in turns:
            role_raw = str(t.get("role") or "").strip().lower()
            txt = _normalize_whitespace(str(t.get("transcript") or t.get("raw_transcript") or ""))
            if not txt:
                continue
            if role_raw in ("t", "teacher", "interviewer", "examiner"):
                last_teacher_q = txt
                continue
            tp = _normalize_whitespace(str(t.get("teacher_prompt") or "")) or last_teacher_q
            query_specs.append(build_query_text(txt, tp, role="student"))

        if not query_specs:
            return []

        vectors = self._embed_texts(query_specs)
        if not vectors:
            return []

        if hasattr(client, "collection_exists"):
            try:
                if not client.collection_exists(self.collection):
                    return []
            except Exception as exc:
                logger.warning(f"[RAG] collection_exists notice: {exc}")
                return []

        best_by_pair: Dict[tuple[str, str], Dict[str, Any]] = {}
        n_limit = max(1, int(top_k_per_turn))
        all_hits: Optional[List[Any]] = None
        if hasattr(client, "query_batch_points"):
            try:
                from qdrant_client.models import QueryRequest

                batch_resp = client.query_batch_points(
                    collection_name=self.collection,
                    requests=[
                        QueryRequest(
                            query=vec,
                            limit=n_limit,
                            score_threshold=float(min_score),
                            with_payload=True,
                        )
                        for vec in vectors
                    ],
                )
                if isinstance(batch_resp, (list, tuple)) and len(batch_resp) == len(vectors):
                    all_hits = [getattr(r, "points", r) or [] for r in batch_resp]
            except Exception as exc:
                logger.debug(f"[RAG] query_batch_points fallback: {exc}")
                all_hits = None

        if all_hits is None:
            all_hits = []
            for vec in vectors:
                try:
                    if hasattr(client, "query_points"):
                        resp = client.query_points(
                            collection_name=self.collection,
                            query=vec,
                            limit=n_limit,
                            score_threshold=float(min_score),
                            with_payload=True,
                        )
                        all_hits.append(getattr(resp, "points", resp) or [])
                    elif hasattr(client, "search"):
                        all_hits.append(client.search(
                            collection_name=self.collection,
                            query_vector=vec,
                            limit=n_limit,
                            score_threshold=float(min_score),
                            with_payload=True,
                        ) or [])
                    else:
                        return []
                except Exception as exc:
                    logger.warning(f"[RAG] Qdrant query notice: {exc}")
                    return []

        for hits in all_hits:
            for hit in hits:
                score = float(getattr(hit, "score", 0.0) if not isinstance(hit, dict) else hit.get("score", 0.0))
                if score < float(min_score):
                    continue
                payload = getattr(hit, "payload", None) if not isinstance(hit, dict) else hit.get("payload")
                if not isinstance(payload, dict):
                    continue
                asr_before = _normalize_whitespace(str(payload.get("asr_before") or ""))
                human_after = _normalize_whitespace(str(payload.get("human_after") or ""))
                tp = _normalize_whitespace(str(payload.get("teacher_prompt") or ""))
                if not asr_before or not human_after:
                    continue
                nb = normalize_for_compare(asr_before)
                na = normalize_for_compare(human_after)
                if not nb or not na or nb == na:
                    continue
                pair_key = (nb, na)
                prev = best_by_pair.get(pair_key)
                if prev is None or score > prev["score"]:
                    best_by_pair[pair_key] = {
                        "teacher_prompt": tp,
                        "asr_before": asr_before,
                        "human_after": human_after,
                        "role": str(payload.get("role") or "student"),
                        "score": round(score, 4),
                    }

        ranked = sorted(best_by_pair.values(), key=lambda x: x["score"], reverse=True)
        return ranked[: int(max_hints)]

    def warm_up(self) -> bool:
        """Pre-load embedder + client so first real request has no cold-start cost (non-fatal)."""
        if not self.enabled:
            return False
        try:
            if self._ensure_client() is None:
                return False
            emb = self._embed_texts(["warm up"])
            return bool(emb)
        except Exception:
            return False

    def health_status(self) -> Dict[str, Any]:
        """Lightweight non-blocking HTTP health status for `/health` endpoint."""
        out: Dict[str, Any] = {
            "enabled": self.enabled,
            "connected": False,
            "url": self.url,
            "collection": self.collection,
            "points_count": None,
            "reason": self._disabled_reason,
        }
        if not self.enabled:
            return out
        try:
            import requests

            col_resp = requests.get(f"{self.url}/collections/{self.collection}", timeout=0.5)
            if col_resp.ok:
                data = col_resp.json().get("result") or {}
                out["connected"] = True
                out["points_count"] = data.get("points_count")
                out["reason"] = None
                return out
            ready_resp = requests.get(f"{self.url}/readyz", timeout=0.5)
            out["connected"] = bool(ready_resp.ok)
            if ready_resp.ok:
                out["points_count"] = 0
                out["reason"] = "collection_not_created_yet"
            else:
                out["reason"] = f"http_{ready_resp.status_code}"
        except Exception as exc:
            out["reason"] = f"unreachable: {exc.__class__.__name__}"
        return out


def get_rag_store() -> AsrCorrectionRagStore:
    """Return process-wide lazy singleton AsrCorrectionRagStore."""
    global _RAG_STORE
    if _RAG_STORE is None:
        with _STORE_LOCK:
            if _RAG_STORE is None:
                _RAG_STORE = AsrCorrectionRagStore()
    return _RAG_STORE


def reset_rag_store() -> None:
    """Reset singleton RAG store (primarily for isolated unit tests)."""
    global _RAG_STORE
    with _STORE_LOCK:
        _RAG_STORE = None
