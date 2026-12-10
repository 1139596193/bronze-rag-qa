"""Zero-API-cost local stress test: strip accession IDs from answerable test queries
and evaluate BM25, Vector, Hybrid, and Hybrid+Rerank at Top-10.
"""

import json
import re
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import yaml
from tqdm import tqdm

from retrievers import (
    BM25Retriever,
    HybridRerankRetriever,
    HybridRetriever,
    VectorRetriever,
    load_chunks,
)


def strip_accession_id(q: str) -> str:
    cleaned = re.sub(r"[（(]典藏号[:：]\s*[^）)]+[）)]", "", q)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    return cleaned


def main() -> None:
    with open("configs/default.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    ret_cfg = cfg["retrieval"]
    tuning_path = Path(cfg["paths"]["dev_tuning"])
    frozen = json.loads(tuning_path.read_text(encoding="utf-8")).get("frozen_config", {})

    chunks = load_chunks(cfg["paths"]["kb_chunks"])
    test_qa = [json.loads(l) for l in open(cfg["paths"]["test_qa"], encoding="utf-8") if l.strip()]
    ans_items = [q for q in test_qa if q["answerable"]]

    bm25_ret = BM25Retriever(chunks)
    vec_ret = VectorRetriever(
        chunks,
        model_name=ret_cfg["embedding_model"],
        query_prefix=ret_cfg["bge_query_prefix"],
    )
    hybrid_ret = HybridRetriever(
        bm25_ret,
        vec_ret,
        rrf_k=int(frozen.get("rrf_k", ret_cfg["rrf_k"])),
        bm25_weight=float(frozen.get("bm25_weight", ret_cfg["bm25_weight"])),
        vector_weight=float(frozen.get("vector_weight", ret_cfg["vector_weight"])),
    )
    rerank_ret = HybridRerankRetriever(
        hybrid_ret,
        reranker_model=ret_cfg["reranker_model"],
        candidate_k=int(frozen.get("rerank_candidates", ret_cfg["rerank_candidates"])),
    )

    ret_map = {
        "BM25-RAG": bm25_ret,
        "Vector-RAG": vec_ret,
        "Hybrid-RAG": hybrid_ret,
        "Hybrid+Rerank": rerank_ret,
    }

    rows: List[Dict[str, Any]] = []
    for label, retriever in ret_map.items():
        r1, r3, r5, mrr_sum = 0, 0, 0, 0.0
        for it in tqdm(ans_items, desc=f"No-ID Top-10 ({label})"):
            q_no_id = strip_accession_id(it["question"])
            gold = set(it["gold_chunk_ids"])
            preds = [c["chunk_id"] for c in retriever.retrieve(q_no_id, top_k=10)]
            if any(c in gold for c in preds[:1]):
                r1 += 1
            if any(c in gold for c in preds[:3]):
                r3 += 1
            if any(c in gold for c in preds[:5]):
                r5 += 1
            for rank, cid in enumerate(preds, start=1):
                if cid in gold:
                    mrr_sum += 1.0 / rank
                    break
        n = max(1, len(ans_items))
        rows.append(
            {
                "method": label,
                "recall@1": round(r1 / n, 4),
                "recall@3": round(r3 / n, 4),
                "recall@5": round(r5 / n, 4),
                "mrr": round(mrr_sum / n, 4),
            }
        )

    df = pd.DataFrame(rows)
    out_path = Path(cfg["paths"]["results_dir"]) / "ablation_no_id.csv"
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"\nSaved {out_path}:")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
