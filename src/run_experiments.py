"""Run dev-set tuning, frozen test-set 4+1 method comparison, and Top-K / Rerank ablation
with JSONL append checkpointing.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Set

import yaml
from tqdm import tqdm

from generator import REFUSAL_PREFIX, generate_answer
from llm_client import get_deepseek_client
from retrievers import (
    BM25Retriever,
    HybridRerankRetriever,
    HybridRetriever,
    VectorRetriever,
    load_chunks,
)


def load_config(path: str = "configs/default.yaml") -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    if not Path(path).exists():
        return rows
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def compute_retrieval_metrics(
    qa_items: List[Dict[str, Any]],
    retrieved_lists: List[List[str]],
) -> Dict[str, float]:
    r1_hits = 0
    r3_hits = 0
    r5_hits = 0
    mrr_sum = 0.0
    n = 0

    for item, preds in zip(qa_items, retrieved_lists):
        if not item["answerable"]:
            continue
        gold = set(item["gold_chunk_ids"])
        if not gold:
            continue
        n += 1
        if any(p in gold for p in preds[:1]):
            r1_hits += 1
        if any(p in gold for p in preds[:3]):
            r3_hits += 1
        if any(p in gold for p in preds[:5]):
            r5_hits += 1
        rr = 0.0
        for rank, cid in enumerate(preds, start=1):
            if cid in gold:
                rr = 1.0 / rank
                break
        mrr_sum += rr

    denom = max(1, n)
    return {
        "num_answerable": n,
        "recall@1": round(r1_hits / denom, 4),
        "recall@3": round(r3_hits / denom, 4),
        "recall@5": round(r5_hits / denom, 4),
        "mrr": round(mrr_sum / denom, 4),
    }


def run_method_on_dataset(
    client: Any,
    qa_items: List[Dict[str, Any]],
    method: str,
    retriever: Any,
    out_path: Path,
    top_k: int,
    cfg: Dict[str, Any],
) -> List[Dict[str, Any]]:
    existing = load_jsonl(str(out_path))
    done_qids: Set[str] = {x["qid"] for x in existing}
    results = list(existing)

    llm_cfg = cfg["llm"]
    ret_cfg = cfg["retrieval"]

    todo = [it for it in qa_items if it["qid"] not in done_qids]
    if todo:
        for it in tqdm(todo, desc=f"{method} (k={top_k}) -> {out_path.name}"):
            res = generate_answer(
                client=client,
                question=it["question"],
                method=method,
                retriever=retriever,
                top_k=top_k,
                max_context_chars=ret_cfg["max_context_chars"],
                model=llm_cfg["model"],
                temperature=llm_cfg["temperature"],
                top_p=llm_cfg["top_p"],
                max_tokens=llm_cfg["max_tokens"],
            )
            record = {
                "qid": it["qid"],
                "question": it["question"],
                "qtype": it["qtype"],
                "answerable": it["answerable"],
                "reference_answer": it["reference_answer"],
                "gold_chunk_ids": it["gold_chunk_ids"],
                "method": method,
                "top_k": top_k,
                **res,
            }
            results.append(record)
            with open(out_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    # Sort deterministically by qid
    qid_order = {it["qid"]: i for i, it in enumerate(qa_items)}
    results.sort(key=lambda x: qid_order.get(x["qid"], 9999))
    return results


def main() -> None:
    cfg = load_config()
    paths = cfg["paths"]
    ret_cfg = cfg["retrieval"]
    results_dir = Path(paths["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    chunks = load_chunks(paths["kb_chunks"])
    dev_qa = load_jsonl(paths["dev_qa"])
    test_qa = load_jsonl(paths["test_qa"])

    print("Initializing retrievers on CPU...")
    bm25_ret = BM25Retriever(chunks)
    vec_ret = VectorRetriever(
        chunks,
        model_name=ret_cfg["embedding_model"],
        query_prefix=ret_cfg["bge_query_prefix"],
    )
    hybrid_ret = HybridRetriever(
        bm25_ret,
        vec_ret,
        rrf_k=ret_cfg["rrf_k"],
        bm25_weight=ret_cfg["bm25_weight"],
        vector_weight=ret_cfg["vector_weight"],
    )

    # 1. Dev Set Tuning (Retrieval grid + Top-K end-to-end)
    print("\n=== Stage 5A: Dev Set Tuning ===")
    rrf_grid = []
    for rrf_k in [40, 60]:
        for w_bm25, w_vec in [(0.5, 0.5), (0.4, 0.6), (0.6, 0.4)]:
            ret_lists = [
                [c["chunk_id"] for c in hybrid_ret.retrieve(it["question"], top_k=5, rrf_k=rrf_k, bm25_weight=w_bm25, vector_weight=w_vec)]
                for it in dev_qa
            ]
            m = compute_retrieval_metrics(dev_qa, ret_lists)
            rrf_grid.append({"rrf_k": rrf_k, "bm25_weight": w_bm25, "vector_weight": w_vec, **m})

    rrf_grid.sort(key=lambda x: (x["mrr"], x["recall@5"], x["recall@3"]), reverse=True)
    best_rrf = rrf_grid[0]
    hybrid_ret.rrf_k = best_rrf["rrf_k"]
    hybrid_ret.bm25_weight = best_rrf["bm25_weight"]
    hybrid_ret.vector_weight = best_rrf["vector_weight"]
    print(f"Best RRF params on dev: {best_rrf}")

    # Compare top_k in {3, 5} on dev retrieval & refusal/citation proxy
    client = get_deepseek_client(cfg["llm"]["base_url"])
    topk_dev_trials = []
    for k_cand in [3, 5]:
        dev_out = results_dir / f".dev_hybrid_k{k_cand}.jsonl"
        preds = run_method_on_dataset(client, dev_qa, "hybrid", hybrid_ret, dev_out, k_cand, cfg)
        ret_m = compute_retrieval_metrics(dev_qa, [p["retrieved_chunk_ids"] for p in preds])
        unans_preds = [p for p in preds if not p["answerable"]]
        refusal_rate = sum(1 for p in unans_preds if p["answer"].startswith(REFUSAL_PREFIX)) / max(1, len(unans_preds))
        avg_lat = sum(p["latency_sec"] for p in preds) / max(1, len(preds))
        topk_dev_trials.append(
            {
                "top_k": k_cand,
                **ret_m,
                "dev_unanswerable_refusal_rate": round(refusal_rate, 4),
                "avg_latency_sec": round(avg_lat, 4),
            }
        )

    # Select best top_k: prioritize recall@top_k and refusal_rate
    best_topk_entry = max(
        topk_dev_trials,
        key=lambda x: (x[f"recall@{x['top_k']}"], x["mrr"], x["dev_unanswerable_refusal_rate"]),
    )
    best_top_k = best_topk_entry["top_k"]

    dev_tuning = {
        "rrf_grid_search": rrf_grid,
        "best_rrf": best_rrf,
        "topk_trials": topk_dev_trials,
        "frozen_config": {
            "top_k": best_top_k,
            "rrf_k": best_rrf["rrf_k"],
            "bm25_weight": best_rrf["bm25_weight"],
            "vector_weight": best_rrf["vector_weight"],
            "rerank_candidates": ret_cfg["rerank_candidates"],
            "max_context_chars": ret_cfg["max_context_chars"],
        },
    }
    with open(paths["dev_tuning"], "w", encoding="utf-8") as f:
        json.dump(dev_tuning, f, ensure_ascii=False, indent=2)
    print(f"Saved frozen dev tuning config to {paths['dev_tuning']}: top_k={best_top_k}")

    # 2. Test Set 4+1 Comparison (Frozen Config)
    print("\n=== Stage 5B: Test Set 4+1 Method Comparison ===")
    rerank_ret = HybridRerankRetriever(
        hybrid_ret,
        reranker_model=ret_cfg["reranker_model"],
        candidate_k=ret_cfg["rerank_candidates"],
    )

    methods = [
        ("direct", None),
        ("bm25", bm25_ret),
        ("vector", vec_ret),
        ("hybrid", hybrid_ret),
        ("hybrid_rerank", rerank_ret),
    ]
    for m_name, m_ret in methods:
        out_file = results_dir / f"preds_{m_name}.jsonl"
        run_method_on_dataset(client, test_qa, m_name, m_ret, out_file, best_top_k, cfg)

    # 3. Ablation on Hybrid-RAG: Top-K in {1, 3, 5, 8}
    print("\n=== Stage 5C: Hybrid-RAG Top-K Ablation ===")
    for k_abl in [1, 3, 5, 8]:
        if k_abl == best_top_k:
            # Reuse test predictions from preds_hybrid.jsonl
            src_p = results_dir / "preds_hybrid.jsonl"
            dst_p = results_dir / f"preds_ablation_hybrid_k{k_abl}.jsonl"
            if not dst_p.exists() and src_p.exists():
                dst_p.write_text(src_p.read_text(encoding="utf-8"), encoding="utf-8")
            continue
        out_file = results_dir / f"preds_ablation_hybrid_k{k_abl}.jsonl"
        run_method_on_dataset(client, test_qa, "hybrid", hybrid_ret, out_file, k_abl, cfg)

    print("All experiments finished successfully!")


if __name__ == "__main__":
    main()
