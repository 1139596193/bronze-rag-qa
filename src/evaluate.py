"""Evaluate retrieval and generation metrics across all 5 methods and ablations,
export human audit CSV, and extract representative error cases.
"""

import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import pandas as pd
import yaml
from tqdm import tqdm

from generator import REFUSAL_PREFIX
from llm_client import call_chat, get_deepseek_client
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


def extract_citations(answer: str) -> List[str]:
    return re.findall(r"\[(QT\d+_c\d+)\]", answer)


def is_refusal(answer: str) -> bool:
    head = answer.strip()[:60]
    return REFUSAL_PREFIX in head


def parse_judge_json(raw: str) -> Dict[str, Any]:
    m = re.search(r"\{.*\}", raw.strip(), flags=re.DOTALL)
    if not m:
        return {"correct": 0, "supported": 0, "reason": "parse_error"}
    try:
        obj = json.loads(m.group(0))
        return {
            "correct": int(bool(obj.get("correct", 0))),
            "supported": int(bool(obj.get("supported", 0))),
            "reason": str(obj.get("reason", "")).strip(),
        }
    except Exception:
        return {"correct": 0, "supported": 0, "reason": "json_error"}


def judge_prediction(
    client: Any,
    item: Dict[str, Any],
    chunk_map: Dict[str, str],
    model: str,
) -> Dict[str, Any]:
    is_rag = item["method"] != "direct"
    if is_refusal(item["answer"]):
        return {"correct": 0, "supported": 0, "reason": "refused_answerable"}

    cited_ids = extract_citations(item["answer"])
    evidence_ids = cited_ids if cited_ids else item.get("retrieved_chunk_ids", [])
    evidence_blocks = []
    for cid in evidence_ids:
        if cid in chunk_map:
            evidence_blocks.append(f"[{cid}]\n{chunk_map[cid]}")
    evidence_str = "\n\n".join(evidence_blocks) if evidence_blocks else "（无引用片段）"

    if is_rag:
        prompt = f"""请作为严格的事实核查裁判，评估模型回答的两项指标（均输出 0 或 1）：
1. `correct`: 模型回答是否与【参考答案】核心事实一致（无矛盾且覆盖关键答案要点）。
2. `supported`: 模型回答中的事实陈述是否完全被【模型实际引用的原文片段】所支撑（若回答正确但引用片段中根本没有该信息，即靠外部记忆作答，则 `supported` 必须为 0）。

【问题】{item['question']}
【参考答案】{item['reference_answer']}
【模型回答】{item['answer']}
【模型实际引用的原文片段】
{evidence_str}

请严格输出 JSON：
{{"correct": 0或1, "supported": 0或1, "reason": "不超过30字的简短说明"}}"""
    else:
        prompt = f"""请作为严格的事实核查裁判，评估无检索基线模型回答的事实一致性（输出 0 或 1）：
1. `correct`: 模型回答是否与【参考答案】核心事实一致（无矛盾且覆盖关键答案要点）。

【问题】{item['question']}
【参考答案】{item['reference_answer']}
【模型回答】{item['answer']}

请严格输出 JSON：
{{"correct": 0或1, "supported": 0, "reason": "不超过30字的简短说明"}}"""

    raw, _ = call_chat(
        client,
        messages=[{"role": "user", "content": prompt}],
        model=model,
        temperature=0.0,
        top_p=1.0,
        max_tokens=160,
    )
    return parse_judge_json(raw)


def load_judge_cache(cache_path: Path) -> Dict[Tuple[str, int, str], Dict[str, Any]]:
    cache: Dict[Tuple[str, int, str], Dict[str, Any]] = {}
    if not cache_path.exists():
        return cache
    for row in load_jsonl(str(cache_path)):
        key = (row["method"], int(row["top_k"]), row["qid"])
        cache[key] = row
    return cache


def evaluate_file(
    pred_path: Path,
    label: str,
    chunk_map: Dict[str, str],
    client: Any,
    model: str,
    cache: Dict[Tuple[str, int, str], Dict[str, Any]],
    cache_path: Path,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    preds = load_jsonl(str(pred_path))
    is_rag = preds[0]["method"] != "direct"

    r1, r3, r5, mrr_sum = 0, 0, 0, 0.0
    ans_count = 0
    unans_count = 0
    correct_sum = 0
    support_sum = 0
    cite_hit_sum = 0
    refusal_sum = 0

    enriched_rows = []
    for it in tqdm(preds, desc=f"Evaluating {label}"):
        key = (it["method"], int(it["top_k"]), it["qid"])
        refused = is_refusal(it["answer"])
        cited_ids = extract_citations(it["answer"])

        if it["answerable"]:
            ans_count += 1
            gold = set(it["gold_chunk_ids"])
            ret_ids = it.get("retrieved_chunk_ids", [])

            if is_rag and gold:
                if any(c in gold for c in ret_ids[:1]):
                    r1 += 1
                if any(c in gold for c in ret_ids[:3]):
                    r3 += 1
                if any(c in gold for c in ret_ids[:5]):
                    r5 += 1
                rr = 0.0
                for rank, cid in enumerate(ret_ids, start=1):
                    if cid in gold:
                        rr = 1.0 / rank
                        break
                mrr_sum += rr

                if any(c in gold for c in cited_ids):
                    cite_hit_sum += 1

            if key in cache:
                j_res = cache[key]
            else:
                j_res = judge_prediction(client, it, chunk_map, model)
                rec = {"method": it["method"], "top_k": int(it["top_k"]), "qid": it["qid"], **j_res}
                cache[key] = rec
                with open(cache_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")

            correct_sum += j_res["correct"]
            support_sum += j_res["supported"]
            judge_correct = j_res["correct"]
            judge_supported = j_res["supported"]
            judge_reason = j_res["reason"]
        else:
            unans_count += 1
            if refused:
                refusal_sum += 1
            judge_correct = int(refused)
            judge_supported = 0
            judge_reason = "correct_refusal" if refused else "failed_to_refuse"

        enriched_rows.append(
            {
                "label": label,
                **it,
                "cited_ids": cited_ids,
                "is_refusal": refused,
                "judge_correct": judge_correct,
                "judge_supported": judge_supported,
                "judge_reason": judge_reason,
            }
        )

    avg_lat = sum(x["latency_sec"] for x in preds) / max(1, len(preds))
    avg_tok = sum(x["total_tokens"] for x in preds) / max(1, len(preds))

    summary = {
        "method": label,
        "top_k": preds[0]["top_k"] if is_rag else 0,
        "recall@1": round(r1 / max(1, ans_count), 4) if is_rag else None,
        "recall@3": round(r3 / max(1, ans_count), 4) if is_rag else None,
        "recall@5": round(r5 / max(1, ans_count), 4) if is_rag else None,
        "mrr": round(mrr_sum / max(1, ans_count), 4) if is_rag else None,
        "answer_accuracy": round(correct_sum / max(1, ans_count), 4),
        "unanswerable_refusal_rate": round(refusal_sum / max(1, unans_count), 4),
        "citation_accuracy": round(cite_hit_sum / max(1, ans_count), 4) if is_rag else None,
        "evidence_support_rate": round(support_sum / max(1, ans_count), 4) if is_rag else None,
        "avg_latency_sec": round(avg_lat, 4),
        "avg_total_tokens": round(avg_tok, 1),
    }
    return summary, enriched_rows


def build_error_cases(
    all_rows_by_method: Dict[str, List[Dict[str, Any]]],
    out_path: Path,
) -> None:
    lines = [
        "# 典型正误案例与预训练数据污染分析 (`results/error_cases.md`)\n",
        "本文档从测试集（120 题）真实运行日志中自动抽取典型案例，涵盖检索漏召回、分块/跨器物信息缺失、RAG 幻觉越界、过度拒答以及 Direct LLM 预训练数据污染对比。\n",
    ]

    by_qid: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for m_label, rows in all_rows_by_method.items():
        for r in rows:
            by_qid.setdefault(r["qid"], {})[m_label] = r

    selected: List[Tuple[str, str, Dict[str, Dict[str, Any]]]] = []

    # 1. Retrieval miss in BM25 but rescued by Vector/Hybrid
    for qid, m_map in by_qid.items():
        bm = m_map.get("BM25-RAG")
        hy = m_map.get("Hybrid-RAG")
        if bm and hy and bm["answerable"]:
            gold = set(bm["gold_chunk_ids"])
            if not (gold & set(bm["retrieved_chunk_ids"])) and (gold & set(hy["retrieved_chunk_ids"])) and hy["judge_correct"] == 1:
                selected.append(("案例 1：BM25 关键词检索漏召回，Hybrid 语义融合成功召回", qid, m_map))
                break

    # 2. Cross-compare partial retrieval / multi-chunk miss
    for qid, m_map in by_qid.items():
        hy = m_map.get("Hybrid-RAG")
        if hy and hy["qtype"] == "cross_compare":
            gold = set(hy["gold_chunk_ids"])
            hit = gold & set(hy["retrieved_chunk_ids"])
            if len(hit) < len(gold):
                selected.append(("案例 2：跨器物对比题检索遗漏部分证据片段", qid, m_map))
                break

    # 3. RAG unsupported / hallucination (correct==1 or 0 but supported==0, non-refusal)
    for qid, m_map in by_qid.items():
        for m_name in ["BM25-RAG", "Vector-RAG", "Hybrid-RAG"]:
            r = m_map.get(m_name)
            if r and r["answerable"] and not r["is_refusal"] and r["judge_supported"] == 0:
                selected.append((f"案例 3：{m_name} 证据未支撑 / 引用错位或越界幻觉", qid, m_map))
                break
        if len(selected) >= 3:
            break

    # 4. Over-refusal on answerable question
    for qid, m_map in by_qid.items():
        for m_name in ["BM25-RAG", "Vector-RAG", "Hybrid-RAG", "Hybrid+Rerank"]:
            r = m_map.get(m_name)
            if r and r["answerable"] and r["is_refusal"]:
                selected.append((f"案例 4：{m_name} 对可回答问题过度拒答", qid, m_map))
                break
        if len(selected) >= 4:
            break

    # 5. Reranker rescue over Hybrid
    for qid, m_map in by_qid.items():
        hy = m_map.get("Hybrid-RAG")
        rr = m_map.get("Hybrid+Rerank")
        if hy and rr and hy["answerable"] and hy["judge_correct"] == 0 and rr["judge_correct"] == 1:
            selected.append(("案例 5：BGE-Reranker 精排纠偏（Hybrid 失败 -> Rerank 成功）", qid, m_map))
            break

    # 6. Pretraining contamination: Direct LLM on OOV famous bronze vs obscure NPM artifact
    for qid, m_map in by_qid.items():
        dl = m_map.get("Direct LLM")
        hy = m_map.get("Hybrid+Rerank")
        if dl and hy and dl["qtype"] == "unanswerable_oov" and not dl["is_refusal"] and hy["is_refusal"]:
            selected.append(("案例 6（预训练数据污染对比 - 知名传世器）：Direct LLM 凭记忆作答而未拒答，RAG 严格守住知识边界", qid, m_map))
            break

    for qid, m_map in by_qid.items():
        dl = m_map.get("Direct LLM")
        hy = m_map.get("Hybrid+Rerank")
        if dl and hy and dl["answerable"] and dl["judge_correct"] == 0 and hy["judge_correct"] == 1:
            selected.append(("案例 7（预训练数据污染对比 - 冷门馆藏器）：Direct LLM 缺乏馆藏记忆导致错误/幻觉，RAG 精准溯源", qid, m_map))
            break

    # 8. Unanswerable detail trap (in-KB artifact, unrecorded detail)
    for qid, m_map in by_qid.items():
        hy = m_map.get("Hybrid+Rerank")
        if hy and hy["qtype"] == "unanswerable_detail":
            selected.append(("案例 8：库内文物未记载细节陷阱题（测试拒答鲁棒性）", qid, m_map))
            break

    for title, qid, m_map in selected:
        sample_any = next(iter(m_map.values()))
        lines.append(f"\n## {title}\n")
        lines.append(f"- **题号 / 类型**：`{qid}` (`{sample_any['qtype']}`, `answerable={sample_any['answerable']}`)\n")
        lines.append(f"- **问题**：{sample_any['question']}\n")
        lines.append(f"- **参考答案**：{sample_any['reference_answer']}\n")
        lines.append(f"- **标准证据块**：`{sample_any['gold_chunk_ids']}`\n")
        for m_label in ["Direct LLM", "BM25-RAG", "Vector-RAG", "Hybrid-RAG", "Hybrid+Rerank"]:
            if m_label not in m_map:
                continue
            r = m_map[m_label]
            lines.append(
                f"  - **{m_label}** (correct={r['judge_correct']}, supported={r['judge_supported']}, "
                f"retrieved=`{r['retrieved_chunk_ids']}`): {r['answer']}\n"
            )

    out_path.write_text("".join(lines), encoding="utf-8")
    print(f"Saved {len(selected)} error/analysis cases to {out_path}")


def compute_untruncated_retrieval(
    cfg: Dict[str, Any],
    chunks: List[Dict[str, Any]],
    test_qa: List[Dict[str, Any]],
    top_n: int = 10,
) -> Dict[str, Dict[str, float]]:
    """Run local CPU retrievers with top_n=10 so Recall@5 and MRR are not truncated by generation top_k=3."""
    ret_cfg = cfg["retrieval"]
    tuning_path = Path(cfg["paths"]["dev_tuning"])
    frozen = {}
    if tuning_path.exists():
        frozen = json.loads(tuning_path.read_text(encoding="utf-8")).get("frozen_config", {})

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
    ans_items = [q for q in test_qa if q["answerable"]]
    out: Dict[str, Dict[str, float]] = {}

    for label, retriever in ret_map.items():
        r1, r3, r5, mrr_sum = 0, 0, 0, 0.0
        for it in tqdm(ans_items, desc=f"Local Top-{top_n} Retrieval ({label})"):
            gold = set(it["gold_chunk_ids"])
            preds = [c["chunk_id"] for c in retriever.retrieve(it["question"], top_k=top_n)]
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
        out[label] = {
            "recall@1": round(r1 / n, 4),
            "recall@3": round(r3 / n, 4),
            "recall@5": round(r5 / n, 4),
            "mrr": round(mrr_sum / n, 4),
        }
    return out


def main() -> None:
    cfg = load_config()
    paths = cfg["paths"]
    results_dir = Path(paths["results_dir"])
    chunks = load_jsonl(paths["kb_chunks"])
    chunk_map = {c["chunk_id"]: c["text"] for c in chunks}
    test_qa = load_jsonl(paths["test_qa"])

    client = get_deepseek_client(cfg["llm"]["base_url"])
    model = cfg["llm"]["model"]
    cache_path = results_dir / ".judge_cache.jsonl"
    cache = load_judge_cache(cache_path)

    # 0. Compute untruncated Top-10 local retrieval metrics (0 LLM calls)
    untruncated_ret = compute_untruncated_retrieval(cfg, chunks, test_qa, top_n=10)

    # 1. Evaluate 4+1 methods on test set
    method_specs = [
        ("Direct LLM", results_dir / "preds_direct.jsonl"),
        ("BM25-RAG", results_dir / "preds_bm25.jsonl"),
        ("Vector-RAG", results_dir / "preds_vector.jsonl"),
        ("Hybrid-RAG", results_dir / "preds_hybrid.jsonl"),
        ("Hybrid+Rerank", results_dir / "preds_hybrid_rerank.jsonl"),
    ]

    summary_rows = []
    all_rows_by_method: Dict[str, List[Dict[str, Any]]] = {}
    audit_rows = []

    for label, p_path in method_specs:
        summ, enriched = evaluate_file(p_path, label, chunk_map, client, model, cache, cache_path)
        if label in untruncated_ret:
            summ.update(untruncated_ret[label])
        summary_rows.append(summ)
        all_rows_by_method[label] = enriched
        for r in enriched:
            audit_rows.append(
                {
                    "method": label,
                    "qid": r["qid"],
                    "qtype": r["qtype"],
                    "answerable": r["answerable"],
                    "question": r["question"],
                    "reference_answer": r["reference_answer"],
                    "model_answer": r["answer"],
                    "retrieved_chunk_ids": ";".join(r["retrieved_chunk_ids"]),
                    "cited_ids": ";".join(r["cited_ids"]),
                    "auto_judge_correct": r["judge_correct"],
                    "auto_judge_supported": r["judge_supported"],
                    "auto_judge_reason": r["judge_reason"],
                    "human_correct_override": "",
                    "human_supported_override": "",
                    "human_notes": "",
                }
            )

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(paths["metrics_summary"], index=False, encoding="utf-8-sig")
    print(f"\nSaved metrics summary to {paths['metrics_summary']}:")
    print(df_summary.to_string(index=False))

    # Save human audit CSV
    df_audit = pd.DataFrame(audit_rows)
    df_audit.to_csv(paths["eval_human_audit"], index=False, encoding="utf-8-sig")
    print(f"Saved human audit CSV ({len(df_audit)} rows) to {paths['eval_human_audit']}")

    # 2. Evaluate Top-K ablation + Rerank tradeoff
    ablation_rows = []
    for k_abl in [1, 3, 5, 8]:
        p_abl = results_dir / f"preds_ablation_hybrid_k{k_abl}.jsonl"
        if p_abl.exists():
            summ, _ = evaluate_file(p_abl, f"Hybrid-RAG (Top-{k_abl})", chunk_map, client, model, cache, cache_path)
            ablation_rows.append(summ)

    # Append Hybrid+Rerank row for direct accuracy-latency comparison
    rerank_summ = [r for r in summary_rows if r["method"] == "Hybrid+Rerank"]
    if rerank_summ:
        ablation_rows.append(rerank_summ[0])

    df_abl = pd.DataFrame(ablation_rows)
    df_abl.to_csv(paths["ablation_results"], index=False, encoding="utf-8-sig")
    print(f"\nSaved ablation results to {paths['ablation_results']}:")
    print(df_abl.to_string(index=False))

    # 3. Extract error cases
    build_error_cases(all_rows_by_method, Path(paths["error_cases"]))


if __name__ == "__main__":
    main()
