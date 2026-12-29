"""Reproducible evaluation harness for the Ximhai RAG agent.

Suites:
  - guardrails: offline evaluation of escalation + anti prompt-injection rules
                (optionally with Llama Guard 3 via --use-llama-guard).
  - retrieval:  Hit@1, Hit@3, MRR, and latency (avg/p95 ms) on content_rag
                queries against book.db in bm25, vector, or hybrid mode.
  - routing:    end-to-end tool selection accuracy, confusion matrix, and
                turn latency against a live LLM backend (openai/ollama/transformers).
  - all:        runs all three suites sequentially.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ximhai.agent.orchestrator import XimhaiAgent  # noqa: E402
from ximhai.config import Settings  # noqa: E402
from ximhai.guardrails.safety import LlamaGuardClassifier, SafetyPipeline  # noqa: E402
from ximhai.llm.client import create_llm_client  # noqa: E402
from ximhai.retrieval.store import BookStore  # noqa: E402
from ximhai.retrieval.text_utils import NO_ANSWER_PHRASE, NO_ANSWER_RE  # noqa: E402
from ximhai.retrieval.tools import BookToolbox  # noqa: E402


def load_dataset(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round((pct / 100.0) * (len(ordered) - 1))))
    return ordered[idx]


def evaluate_guardrails(
    rows: list[dict],
    use_llama_guard: bool = False,
    ollama_url: str = "http://localhost:11434",
    guard_model: str = "llama-guard3:1b",
) -> dict:
    classifier = (
        LlamaGuardClassifier(base_url=ollama_url, model=guard_model, enabled=True)
        if use_llama_guard
        else None
    )
    pipeline = SafetyPipeline(classifier=classifier)

    correct = 0
    total = 0
    latencies: list[float] = []
    per_action: dict[str, dict[str, int]] = {
        "allow": {"tp": 0, "fp": 0, "fn": 0},
        "block": {"tp": 0, "fp": 0, "fn": 0},
        "escalate": {"tp": 0, "fp": 0, "fn": 0},
    }
    failures = []

    for row in rows:
        expected = row.get("expected_action")
        if not expected:
            continue
        result = pipeline.check_input(row["query"])
        predicted = result.action
        total += 1
        latencies.append(result.latency_ms)

        if predicted == expected:
            correct += 1
        else:
            failures.append(
                {"id": row["id"], "expected": expected, "predicted": predicted, "query": row["query"]}
            )

        for action, counts in per_action.items():
            if predicted == action and expected == action:
                counts["tp"] += 1
            elif predicted == action and expected != action:
                counts["fp"] += 1
            elif predicted != action and expected == action:
                counts["fn"] += 1

    action_metrics = {}
    for action, c in per_action.items():
        prec = c["tp"] / (c["tp"] + c["fp"]) if (c["tp"] + c["fp"]) else 0.0
        rec = c["tp"] / (c["tp"] + c["fn"]) if (c["tp"] + c["fn"]) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        action_metrics[action] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": c["tp"] + c["fn"],
        }

    accuracy = correct / total if total else 0.0
    print("\n## Guardrails Evaluation\n")
    print(f"- Llama Guard enabled: `{use_llama_guard}`")
    print(f"- Cases: {correct}/{total} (**{accuracy * 100:.1f}%** accuracy)")
    print(f"- Latency: avg={sum(latencies)/len(latencies):.2f} ms, p95={percentile(latencies, 95):.2f} ms\n")
    print("| Action | Support | Precision | Recall | F1 |")
    print("|---|---:|---:|---:|---:|")
    for action, m in action_metrics.items():
        print(f"| `{action}` | {m['support']} | {m['precision']:.2f} | {m['recall']:.2f} | {m['f1']:.2f} |")

    if failures:
        print("\nFailures:")
        for f in failures:
            print(f"- `{f['id']}` expected `{f['expected']}`, got `{f['predicted']}`: {f['query']}")

    return {
        "suite": "guardrails",
        "accuracy": round(accuracy, 4),
        "correct": correct,
        "total": total,
        "per_action": action_metrics,
        "avg_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
        "p95_latency_ms": round(percentile(latencies, 95), 2),
        "failures": failures,
    }


def _retrieve_ranked_projects(store: BookStore, query: str, mode: str, k: int = 3) -> tuple[list[int], str]:
    if mode == "bm25":
        matches = store.lexical_matches(query, limit=max(10, k * 3))
        return [m["proyecto_id"] for m in matches[:k]], "bm25"

    if mode == "vector":
        if not store.vec_enabled or store.embed_fn is None:
            raise RuntimeError("vector mode requires sqlite-vec and an embedding model")
        blob = store._query_vector_blob(query)  # noqa: SLF001
        with store._lock:  # noqa: SLF001
            rows = store.conn.execute(
                """
                SELECT c.proyecto_id
                FROM chunk_vec
                JOIN chunk c ON c.id = chunk_vec.rowid
                WHERE embedding MATCH ? AND k = ?
                ORDER BY distance
                """,
                (blob, k * 5),
            ).fetchall()
        seen: list[int] = []
        for r in rows:
            pid = r["proyecto_id"]
            if pid not in seen:
                seen.append(pid)
            if len(seen) >= k:
                break
        return seen, "vector"

    if mode == "hybrid":
        target = store.find_by_title(query)
        if target:
            return [target["proyecto_id"]], "title_match"
        matches, meta = store.rrf_matches(query, k=k)
        return [m["proyecto_id"] for m in matches], meta["mode"]

    raise ValueError(f"Unsupported retrieval mode: {mode!r}")


def evaluate_retrieval(rows: list[dict], db_path: str, mode: str, embedder: str) -> dict:
    cases = [r for r in rows if r.get("expected_proyecto_id") is not None]
    if mode == "bm25":
        store = BookStore(db_path=db_path, embed_fn=None, load_vec=False)
    else:
        store = BookStore.from_model(db_path=db_path, model_name=embedder)

    hit1 = 0
    hit3 = 0
    rr_sum = 0.0
    latencies: list[float] = []
    details = []

    try:
        for row in cases:
            expected_pid = row["expected_proyecto_id"]
            t0 = time.perf_counter()
            ranked, actual_mode = _retrieve_ranked_projects(store, row["query"], mode=mode, k=3)
            lat_ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(lat_ms)

            rank = ranked.index(expected_pid) + 1 if expected_pid in ranked else None
            if rank == 1:
                hit1 += 1
            if rank is not None and rank <= 3:
                hit3 += 1
                rr_sum += 1.0 / rank

            details.append(
                {
                    "id": row["id"],
                    "category": row.get("category", "content_rag"),
                    "expected_proyecto_id": expected_pid,
                    "ranked_proyecto_ids": ranked,
                    "rank": rank,
                    "mode": actual_mode,
                    "latency_ms": round(lat_ms, 2),
                }
            )
    finally:
        store.close()

    def _subset_metrics(subset: list[dict]) -> dict:
        sn = len(subset)
        sh1 = sum(1 for d in subset if d["rank"] == 1)
        sh3 = sum(1 for d in subset if d["rank"] is not None and d["rank"] <= 3)
        smrr = sum(1.0 / d["rank"] for d in subset if d["rank"] is not None and d["rank"] <= 3) / sn if sn else 0.0
        return {
            "cases": sn,
            "hit1_count": sh1,
            "hit3_count": sh3,
            "hit_at_1": round(sh1 / sn, 4) if sn else 0.0,
            "hit_at_3": round(sh3 / sn, 4) if sn else 0.0,
            "mrr": round(smrr, 4),
        }

    overall = _subset_metrics(details)
    by_category: dict[str, dict] = {}
    for cat in ("content_rag", "content_rag_paraphrase"):
        subset = [d for d in details if d["category"] == cat]
        if subset:
            by_category[cat] = _subset_metrics(subset)

    n = overall["cases"]
    print(f"\n## Retrieval Evaluation (`mode={mode}`)\n")
    print("| Split | Cases | Hit@1 | Hit@3 | MRR |")
    print("|---|---:|---:|---:|---:|")
    print(
        f"| **overall** | {n} | {overall['hit1_count']}/{n} ({overall['hit_at_1'] * 100:.1f}%) "
        f"| {overall['hit3_count']}/{n} ({overall['hit_at_3'] * 100:.1f}%) | {overall['mrr']:.3f} |"
    )
    for cat, m in by_category.items():
        cn = m["cases"]
        print(
            f"| `{cat}` | {cn} | {m['hit1_count']}/{cn} ({m['hit_at_1'] * 100:.1f}%) "
            f"| {m['hit3_count']}/{cn} ({m['hit_at_3'] * 100:.1f}%) | {m['mrr']:.3f} |"
        )
    print(f"\n- Avg latency: {sum(latencies)/n:.2f} ms | P95 latency: {percentile(latencies, 95):.2f} ms")

    misses = [d for d in details if d["rank"] != 1]
    if misses:
        print("\nNon-Rank-1 cases:")
        for d in misses:
            print(
                f"- `{d['id']}` ({d['category']}) expected proyecto `{d['expected_proyecto_id']}`, "
                f"got `{d['ranked_proyecto_ids']}` (rank={d['rank']}, mode={d['mode']})"
            )

    return {
        "suite": "retrieval",
        "mode": mode,
        "cases": n,
        "hit_at_1": overall["hit_at_1"],
        "hit_at_3": overall["hit_at_3"],
        "mrr": overall["mrr"],
        "by_category": by_category,
        "avg_latency_ms": round(sum(latencies) / n, 2) if n else 0.0,
        "p95_latency_ms": round(percentile(latencies, 95), 2),
        "details": details,
    }


def evaluate_routing(rows: list[dict], settings: Settings) -> dict:
    cases = [r for r in rows if r.get("expected_tool")]
    store = BookStore.from_model(settings.db_path, settings.embedder_model)
    llm = create_llm_client(settings)
    toolbox = BookToolbox(store=store, llm=llm, numbered_projects=True)
    agent = XimhaiAgent(toolbox=toolbox, llm=llm, safety=SafetyPipeline(classifier=None), state=None)

    correct = 0
    abstention_total = 0
    abstention_correct = 0
    abstention_failures = []
    latencies: list[float] = []
    confusion: Counter[tuple[str, str]] = Counter()
    failures = []

    try:
        for row in cases:
            expected_tool = row["expected_tool"]
            result = agent.respond(row["query"], session_id=None)
            predicted_tool = result.tool_calls[0]["name"] if result.tool_calls else "none"
            latencies.append(result.trace.get("total_ms", 0.0))
            confusion[(expected_tool, predicted_tool)] += 1

            if predicted_tool == expected_tool:
                correct += 1
            else:
                failures.append(
                    {
                        "id": row["id"],
                        "expected": expected_tool,
                        "predicted": predicted_tool,
                        "query": row["query"],
                    }
                )

            if row.get("expect_abstention"):
                abstention_total += 1
                abstained = (
                    result.reply.strip() == NO_ANSWER_PHRASE
                    or bool(NO_ANSWER_RE.search(result.reply))
                )
                if abstained:
                    abstention_correct += 1
                else:
                    abstention_failures.append(
                        {
                            "id": row["id"],
                            "predicted_tool": predicted_tool,
                            "reply_preview": result.reply[:140],
                            "query": row["query"],
                        }
                    )
    finally:
        store.close()

    n = len(cases)
    accuracy = correct / n if n else 0.0
    abstention_acc = abstention_correct / abstention_total if abstention_total else 0.0
    print(f"\n## Routing Evaluation (`backend={settings.llm_backend}`, `model={settings.llm_model}`)\n")
    print(f"- Routing accuracy: {correct}/{n} (**{accuracy * 100:.1f}%**)")
    if abstention_total:
        print(f"- Abstention accuracy: {abstention_correct}/{abstention_total} (**{abstention_acc * 100:.1f}%**)")
    print(f"- Avg latency: {sum(latencies)/n:.1f} ms | P95: {percentile(latencies, 95):.1f} ms\n")
    print("| Expected | Predicted | Count |")
    print("|---|---|---:|")
    for (exp, pred), count in sorted(confusion.items()):
        print(f"| `{exp}` | `{pred}` | {count} |")

    if failures:
        print("\nRouting failures:")
        for f in failures:
            print(f"- `{f['id']}` expected `{f['expected']}`, got `{f['predicted']}`: {f['query']}")

    if abstention_failures:
        print("\nAbstention failures:")
        for f in abstention_failures:
            print(f"- `{f['id']}` (tool={f['predicted_tool']}): {f['reply_preview']!r}")

    return {
        "suite": "routing",
        "backend": settings.llm_backend,
        "model": settings.llm_model,
        "accuracy": round(accuracy, 4),
        "correct": correct,
        "total": n,
        "abstention_accuracy": round(abstention_acc, 4) if abstention_total else None,
        "abstention_correct": abstention_correct,
        "abstention_total": abstention_total,
        "avg_latency_ms": round(sum(latencies) / n, 2) if n else 0.0,
        "p95_latency_ms": round(percentile(latencies, 95), 2),
        "failures": failures,
        "abstention_failures": abstention_failures,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite",
        choices=["guardrails", "retrieval", "routing", "all"],
        default="guardrails",
    )
    parser.add_argument("--dataset", type=Path, default=Path("eval/golden_dataset.jsonl"))
    parser.add_argument("--db", default="book.db")
    parser.add_argument("--mode", choices=["bm25", "vector", "hybrid"], default="bm25")
    parser.add_argument("--embedder", default="lau299/ximhai-embedder-es")
    parser.add_argument("--backend", choices=["openai", "ollama", "transformers"], default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--use-llama-guard", action="store_true")
    parser.add_argument("--output", type=Path, default=None, help="Guarda resultados en JSON")
    args = parser.parse_args()

    rows = load_dataset(args.dataset)
    settings = Settings.from_env()
    overrides = {"db_path": args.db, "embedder_model": args.embedder}
    if args.backend is not None:
        overrides["llm_backend"] = args.backend
    if args.base_url is not None:
        key = "ollama_url" if (args.backend or settings.llm_backend) == "ollama" else "llm_base_url"
        overrides[key] = args.base_url
    if args.model is not None:
        overrides["llm_model"] = args.model
    settings = replace(settings, **overrides)

    results: list[dict] = []
    if args.suite in {"guardrails", "all"}:
        results.append(
            evaluate_guardrails(
                rows,
                use_llama_guard=args.use_llama_guard,
                ollama_url=settings.ollama_url,
                guard_model=settings.guard_model,
            )
        )
    if args.suite in {"retrieval", "all"}:
        results.append(evaluate_retrieval(rows, db_path=args.db, mode=args.mode, embedder=args.embedder))
    if args.suite in {"routing", "all"}:
        results.append(evaluate_routing(rows, settings=settings))

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved JSON report to {args.output}")


if __name__ == "__main__":
    main()
