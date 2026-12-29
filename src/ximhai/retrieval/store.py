"""Thread-safe SQLite store combining structured queries, sqlite-vec, and FTS5/BM25."""

from __future__ import annotations

import logging
import sqlite3
import threading
from difflib import SequenceMatcher
from typing import Callable

import numpy as np

from ximhai.retrieval.text_utils import extract_quoted, fts_query, normalize

logger = logging.getLogger(__name__)

TOP_K = 3
WINDOW_SIZE = 5
MAX_CONTEXT_CHUNKS = 50
FULL_FALLBACK_WINDOW = 10
MAX_TOTAL_CONTEXT_CHARS = 20000
RRF_K = 60
RRF_VECTOR_WEIGHT = 1.1
RRF_LEXICAL_WEIGHT = 1.0
RRF_MIN_RATIO = 0.80
RRF_CANDIDATE_POOL = 10
MAX_VECTOR_ONLY_DISTANCE = 1.25
LEXICAL_FALLBACK_LIMIT = 5
TITLE_MATCH_THRESHOLD = 0.6
QUOTE_CONTEXT_BEFORE = 2
QUOTE_CONTEXT_AFTER = 2


def reciprocal_rank_fusion(
    vector_matches: list[dict],
    lexical_matches: list[dict],
    k_rrf: int = RRF_K,
    vector_weight: float = RRF_VECTOR_WEIGHT,
    lexical_weight: float = RRF_LEXICAL_WEIGHT,
) -> list[dict]:
    """Fuses distinct project rankings from vector and BM25 search via RRF.

    `vector_weight > lexical_weight` breaks ties in favor of semantic matches
    when a project appears in only one list (e.g. pure paraphrase queries).
    """
    by_project: dict[int, dict] = {}

    for rank, match in enumerate(vector_matches, start=1):
        pid = match["proyecto_id"]
        if pid in by_project:
            continue
        entry = dict(match)
        entry["vector_rank"] = rank
        entry["lexical_rank"] = None
        entry["rrf_score"] = vector_weight / (k_rrf + rank)
        by_project[pid] = entry

    for rank, match in enumerate(lexical_matches, start=1):
        pid = match["proyecto_id"]
        if pid in by_project:
            entry = by_project[pid]
            if entry["lexical_rank"] is None:
                entry["lexical_rank"] = rank
                entry["rrf_score"] += lexical_weight / (k_rrf + rank)
        else:
            entry = dict(match)
            entry["vector_rank"] = None
            entry["lexical_rank"] = rank
            entry["rrf_score"] = lexical_weight / (k_rrf + rank)
            by_project[pid] = entry

    return sorted(by_project.values(), key=lambda m: m["rrf_score"], reverse=True)


class BookStore:
    """Encapsulates all database access with graceful BM25-only fallback when
    `sqlite-vec` or an embedding function is unavailable."""

    def __init__(
        self,
        db_path: str,
        embed_fn: Callable[[str], np.ndarray] | None = None,
        load_vec: bool = True,
    ) -> None:
        self.db_path = db_path
        self.embed_fn = embed_fn
        self._lock = threading.Lock()
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.vec_enabled = False

        if load_vec:
            try:
                import sqlite_vec

                self.conn.enable_load_extension(True)
                sqlite_vec.load(self.conn)
                self.conn.enable_load_extension(False)
                self.vec_enabled = True
            except Exception as exc:  # noqa: BLE001
                logger.warning("sqlite-vec unavailable (%s); continuing in SQL + FTS5/BM25 mode", exc)
                try:
                    self.conn.enable_load_extension(False)
                except Exception:  # noqa: BLE001
                    pass

    @classmethod
    def from_model(cls, db_path: str, model_name: str) -> "BookStore":
        """Loads a SentenceTransformer model lazily and returns a vector-enabled BookStore."""
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_name)

        def _embed(text: str) -> np.ndarray:
            return model.encode([text], normalize_embeddings=True)[0]

        return cls(db_path=db_path, embed_fn=_embed, load_vec=True)

    def __enter__(self) -> "BookStore":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    def _query_vector_blob(self, text: str) -> bytes:
        vec = np.asarray(self.embed_fn(text), dtype="float32")
        return vec.tobytes()

    def list_projects(self, numbered: bool = False) -> str:
        with self._lock:
            rows = self.conn.execute(
                """
                SELECT cf.title AS campo, p.title AS proyecto
                FROM proyecto p
                JOIN campo_formativo cf ON cf.id = p.campo_formativo_id
                ORDER BY cf.page_start, p.page_start
                """
            ).fetchall()

        if numbered:
            lines = ["Campos formativos y Proyectos del libro:"]
            current_campo = None
            for i, row in enumerate(rows, 1):
                if row["campo"] != current_campo:
                    current_campo = row["campo"]
                    lines.append(f"\n{current_campo} (campo formativo)")
                lines.append(f"{i}. {row['proyecto']}")
            return "\n".join(lines)

        lines = ["El libro se organiza en los siguientes Campos formativos y Proyectos:"]
        current_campo = None
        for row in rows:
            if row["campo"] != current_campo:
                current_campo = row["campo"]
                lines.append(f"\nCampo formativo: {current_campo}")
            lines.append(f"  - {row['proyecto']}")
        return "\n".join(lines)

    def lexical_matches(self, ask: str, limit: int = LEXICAL_FALLBACK_LIMIT) -> list[dict]:
        query = fts_query(ask)
        if not query:
            return []
        with self._lock:
            rows = self.conn.execute(
                """
                SELECT c.id, c.proyecto_id, p.title AS proyecto_title, cf.title AS campo_title,
                       bm25(chunk_fts) AS score
                FROM chunk_fts
                JOIN chunk c ON c.id = chunk_fts.rowid
                JOIN proyecto p ON p.id = c.proyecto_id
                LEFT JOIN campo_formativo cf ON cf.id = p.campo_formativo_id
                WHERE chunk_fts MATCH ?
                ORDER BY score
                LIMIT ?
                """,
                (query, limit),
            ).fetchall()

        seen_proyectos: set[int] = set()
        distinct: list[dict] = []
        for row in rows:
            pid = row["proyecto_id"]
            if pid in seen_proyectos:
                continue
            seen_proyectos.add(pid)
            distinct.append(dict(row))
        return distinct

    def find_by_title(self, ask: str) -> dict | None:
        ask_norm = normalize(ask)
        if not ask_norm:
            return None

        with self._lock:
            rows = self.conn.execute(
                """
                SELECT p.id AS proyecto_id, p.title AS proyecto_title, cf.title AS campo_title
                FROM proyecto p
                LEFT JOIN campo_formativo cf ON cf.id = p.campo_formativo_id
                """
            ).fetchall()

        best = None
        best_score = 0.0
        for row in rows:
            title_norm = normalize(row["proyecto_title"])
            if not title_norm:
                continue
            if title_norm in ask_norm:
                best = row
                best_score = 1.0
                break
            score = SequenceMatcher(None, ask_norm, title_norm).ratio()
            if score > best_score:
                best_score = score
                best = row

        if best is None or best_score < TITLE_MATCH_THRESHOLD:
            return None

        with self._lock:
            first_chunk = self.conn.execute(
                "SELECT id FROM chunk WHERE proyecto_id = ? ORDER BY id LIMIT 1",
                (best["proyecto_id"],),
            ).fetchone()
        if first_chunk is None:
            return None

        return {
            "id": first_chunk["id"],
            "proyecto_id": best["proyecto_id"],
            "proyecto_title": best["proyecto_title"],
            "campo_title": best["campo_title"],
        }

    def find_best_chunk_in_proyecto(self, ask: str, proyecto_id: int) -> dict | None:
        if not self.vec_enabled or self.embed_fn is None:
            with self._lock:
                row = self.conn.execute(
                    """
                    SELECT c.id, c.proyecto_id, p.title AS proyecto_title, cf.title AS campo_title
                    FROM chunk c
                    JOIN proyecto p ON p.id = c.proyecto_id
                    LEFT JOIN campo_formativo cf ON cf.id = p.campo_formativo_id
                    WHERE c.proyecto_id = ?
                    ORDER BY c.id
                    LIMIT 1
                    """,
                    (proyecto_id,),
                ).fetchone()
            return dict(row) if row else None

        query_blob = self._query_vector_blob(ask)
        with self._lock:
            row = self.conn.execute(
                """
                SELECT c.id, c.proyecto_id, p.title AS proyecto_title, cf.title AS campo_title,
                       vec_distance_l2(cv.embedding, ?) AS distance
                FROM chunk c
                JOIN chunk_vec cv ON cv.rowid = c.id
                JOIN proyecto p ON p.id = c.proyecto_id
                LEFT JOIN campo_formativo cf ON cf.id = p.campo_formativo_id
                WHERE c.proyecto_id = ?
                ORDER BY distance
                LIMIT 1
                """,
                (query_blob, proyecto_id),
            ).fetchone()
        return dict(row) if row else None

    def vector_matches(self, ask: str, k: int = RRF_CANDIDATE_POOL) -> list[dict]:
        """Returns up to `k` distinct projects ordered by L2 distance."""
        if not self.vec_enabled or self.embed_fn is None:
            return []

        query_blob = self._query_vector_blob(ask)
        raw_k = max(k * 3, 20)
        with self._lock:
            rows = self.conn.execute(
                """
                SELECT c.id, c.proyecto_id, p.title AS proyecto_title, cf.title AS campo_title, distance
                FROM chunk_vec
                JOIN chunk c ON c.id = chunk_vec.rowid
                JOIN proyecto p ON p.id = c.proyecto_id
                LEFT JOIN campo_formativo cf ON cf.id = p.campo_formativo_id
                WHERE embedding MATCH ? AND k = ?
                ORDER BY distance
                """,
                (query_blob, raw_k),
            ).fetchall()

        seen_proyectos: set[int] = set()
        distinct: list[dict] = []
        for row in rows:
            pid = row["proyecto_id"]
            if pid in seen_proyectos:
                continue
            seen_proyectos.add(pid)
            distinct.append(dict(row))
            if len(distinct) >= k:
                break
        return distinct

    def rrf_matches(
        self,
        ask: str,
        k: int = TOP_K,
        candidate_pool: int = RRF_CANDIDATE_POOL,
    ) -> tuple[list[dict], dict]:
        """Combines vector and BM25 rankings using Reciprocal Rank Fusion."""
        if not self.vec_enabled or self.embed_fn is None:
            lexical = self.lexical_matches(ask, limit=max(candidate_pool, k * 2))
            return lexical[:k], {"mode": "lexical_only", "best_distance": None}

        vec = self.vector_matches(ask, k=candidate_pool)
        lex = self.lexical_matches(ask, limit=candidate_pool)
        best_distance = float(vec[0]["distance"]) if vec else None

        if not vec and not lex:
            return [], {"mode": "rrf", "best_distance": None}

        if not lex and best_distance is not None and best_distance > MAX_VECTOR_ONLY_DISTANCE:
            logger.debug(
                "No lexical matches and best vector distance %.4f > %.2f; returning empty",
                best_distance,
                MAX_VECTOR_ONLY_DISTANCE,
            )
            return [], {"mode": "rrf_no_match", "best_distance": best_distance}

        fused = reciprocal_rank_fusion(vec, lex)
        logger.debug(
            "RRF matches: %s | best_distance=%s",
            [(m["proyecto_title"], round(m["rrf_score"], 5)) for m in fused[:k]],
            f"{best_distance:.4f}" if best_distance is not None else "None",
        )
        return fused[:k], {"mode": "rrf", "best_distance": best_distance}

    def find_matches(self, ask: str, k: int = TOP_K) -> tuple[list[dict], dict]:
        """Hybrid retrieval via RRF with a relative score margin for focused context."""
        matches, meta = self.rrf_matches(ask, k=k)
        if not matches or meta["mode"] == "lexical_only":
            return matches, meta

        best_score = matches[0]["rrf_score"]
        min_score = best_score * RRF_MIN_RATIO
        filtered = [m for m in matches if m["rrf_score"] >= min_score]
        return filtered or matches[:1], meta

    def find_quote_location(self, quoted: str) -> dict | None:
        quoted_norm = normalize(quoted)
        if not quoted_norm:
            return None
        with self._lock:
            rows = self.conn.execute(
                """
                SELECT c.page_start, c.page_end, p.title AS proyecto_title,
                       cf.title AS campo_title, c.text
                FROM chunk c
                JOIN proyecto p ON p.id = c.proyecto_id
                LEFT JOIN campo_formativo cf ON cf.id = p.campo_formativo_id
                ORDER BY c.id
                """
            ).fetchall()
        match = None
        for row in rows:
            if quoted_norm in normalize(row["text"]):
                match = row
        return dict(match) if match else None

    def describe_quote_location(self, quoted: str) -> str | None:
        match = self.find_quote_location(quoted)
        if match is None:
            return None
        if match["page_start"] == match["page_end"]:
            pages = f"la página {match['page_start']}"
        else:
            pages = f"las páginas {match['page_start']}-{match['page_end']}"
        campo = f" (Campo formativo: {match['campo_title']})" if match["campo_title"] else ""
        return f'"{quoted}" pertenece al Proyecto "{match["proyecto_title"]}"{campo}, en {pages}.'

    def fetch_all_chunks(self, proyecto_id: int) -> list[dict]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT id, text FROM chunk WHERE proyecto_id = ? ORDER BY id",
                (proyecto_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def fetch_window(self, proyecto_id: int, matched_chunk_id: int, window: int = WINDOW_SIZE) -> str:
        rows = self.fetch_all_chunks(proyecto_id)
        ids = [row["id"] for row in rows]
        center = ids.index(matched_chunk_id)
        selected = rows[max(0, center - window) : center + window]
        return "\n\n".join(row["text"] for row in selected)

    def fetch_fase(self, proyecto_id: int, fase: str) -> str | None:
        with self._lock:
            rows = self.conn.execute(
                "SELECT text FROM chunk WHERE proyecto_id = ? AND fase = ? ORDER BY id",
                (proyecto_id, fase),
            ).fetchall()
        if not rows:
            return None
        return "\n\n".join(row["text"] for row in rows)

    def describe_proyecto_fases(self, proyecto_id: int) -> str | None:
        with self._lock:
            rows = self.conn.execute(
                "SELECT fase, text FROM chunk WHERE proyecto_id = ? AND fase IS NOT NULL ORDER BY id",
                (proyecto_id,),
            ).fetchall()
        if not rows:
            return None
        seen: dict[str, str] = {}
        for row in rows:
            seen.setdefault(row["fase"], row["text"])
        lines = []
        for fase, text in seen.items():
            snippet = text[:180].rsplit(" ", 1)[0]
            lines.append(f"- {fase}: {snippet}...")
        return "\n".join(lines)

    def fetch_around_quote(self, proyecto_id: int, quoted: str) -> str | None:
        rows = self.fetch_all_chunks(proyecto_id)
        quoted_norm = normalize(quoted)
        match_idx = None
        for i, row in enumerate(rows):
            if quoted_norm in normalize(row["text"]):
                match_idx = i
        if match_idx is None:
            return None
        window = rows[max(0, match_idx - QUOTE_CONTEXT_BEFORE) : match_idx + QUOTE_CONTEXT_AFTER + 1]
        return "\n\n".join(row["text"] for row in window)

    def fetch_full(self, proyecto_id: int, matched_chunk_id: int) -> str:
        rows = self.fetch_all_chunks(proyecto_id)
        if len(rows) > MAX_CONTEXT_CHUNKS:
            ids = [row["id"] for row in rows]
            center = ids.index(matched_chunk_id)
            rows = rows[max(0, center - FULL_FALLBACK_WINDOW) : center + FULL_FALLBACK_WINDOW]
        return "\n\n".join(row["text"] for row in rows)

    def search_context(
        self,
        ask: str,
        k: int = TOP_K,
        full: bool = False,
    ) -> tuple[str, list, dict]:
        """Returns `(status, payload, metadata)` where status is
        `'ok' | 'too_broad' | 'not_found'`."""
        matches: list[dict] = []
        quoted = extract_quoted(ask)
        meta: dict = {"mode": "unknown", "best_distance": None, "projects": [], "total_chars": 0}

        target_proyecto = self.find_by_title(ask)
        if not target_proyecto and quoted:
            lexical = self.lexical_matches(quoted)
            if lexical:
                target_proyecto = lexical[0]

        if target_proyecto:
            anchor = self.find_best_chunk_in_proyecto(ask, target_proyecto["proyecto_id"])
            if anchor:
                logger.debug(
                    "Project-scoped retrieval: %r (distance=%s)",
                    target_proyecto["proyecto_title"],
                    anchor.get("distance"),
                )
                matches = [anchor]
                meta["mode"] = "project_scoped"
                meta["best_distance"] = anchor.get("distance")
            else:
                matches = [target_proyecto]
                meta["mode"] = "title_match"

        if not matches:
            matches, match_meta = self.find_matches(ask, k)
            meta["mode"] = match_meta["mode"]
            meta["best_distance"] = match_meta["best_distance"]

        if not matches:
            return "not_found", [], meta

        topics = [(m["proyecto_title"], m["campo_title"]) for m in matches]
        meta["projects"] = [m["proyecto_title"] for m in matches]

        fetch = self.fetch_full if full else self.fetch_window
        contexts = [(m["proyecto_title"], fetch(m["proyecto_id"], m["id"])) for m in matches]
        total_chars = sum(len(text) for _, text in contexts)
        meta["total_chars"] = total_chars

        if total_chars > MAX_TOTAL_CONTEXT_CHARS:
            return "too_broad", topics, meta
        return "ok", contexts, meta
