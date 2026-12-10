"""Interactive Streamlit Prototype for the Bronze Artifact RAG QA System."""

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

import streamlit as st
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from generator import REFUSAL_PREFIX, generate_answer
from llm_client import get_deepseek_client
from retrievers import (
    BM25Retriever,
    HybridRerankRetriever,
    HybridRetriever,
    VectorRetriever,
    load_chunks,
)

st.set_page_config(
    page_title="青铜器文物知识智能问答系统",
    page_icon="🏺",
    layout="wide",
)


@st.cache_resource
def load_system():
    with open(ROOT_DIR / "configs" / "default.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    tuning_path = ROOT_DIR / cfg["paths"]["dev_tuning"]
    if tuning_path.exists():
        tuning = json.loads(tuning_path.read_text(encoding="utf-8"))
        frozen = tuning.get("frozen_config", {})
    else:
        frozen = {}

    ret_cfg = cfg["retrieval"]
    top_k = int(frozen.get("top_k", ret_cfg["top_k"]))
    rrf_k = int(frozen.get("rrf_k", ret_cfg["rrf_k"]))
    w_bm25 = float(frozen.get("bm25_weight", ret_cfg["bm25_weight"]))
    w_vec = float(frozen.get("vector_weight", ret_cfg["vector_weight"]))

    chunks = load_chunks(str(ROOT_DIR / cfg["paths"]["kb_chunks"]))
    chunk_map = {c["chunk_id"]: c for c in chunks}

    bm25_ret = BM25Retriever(chunks)
    vec_ret = VectorRetriever(
        chunks,
        model_name=ret_cfg["embedding_model"],
        query_prefix=ret_cfg["bge_query_prefix"],
        cache_dir=str(ROOT_DIR / ".cache"),
    )
    hybrid_ret = HybridRetriever(
        bm25_ret,
        vec_ret,
        rrf_k=rrf_k,
        bm25_weight=w_bm25,
        vector_weight=w_vec,
    )
    rerank_ret = HybridRerankRetriever(
        hybrid_ret,
        reranker_model=ret_cfg["reranker_model"],
        candidate_k=int(frozen.get("rerank_candidates", ret_cfg["rerank_candidates"])),
    )
    client = get_deepseek_client(cfg["llm"]["base_url"])

    return {
        "cfg": cfg,
        "top_k": top_k,
        "chunk_map": chunk_map,
        "client": client,
        "retrievers": {
            "Direct LLM": ("direct", None),
            "BM25-RAG": ("bm25", bm25_ret),
            "Vector-RAG": ("vector", vec_ret),
            "Hybrid-RAG": ("hybrid", hybrid_ret),
            "Hybrid+Rerank": ("hybrid_rerank", rerank_ret),
        },
    }


@st.cache_data
def load_preset_questions() -> List[Dict[str, Any]]:
    test_path = ROOT_DIR / "data" / "test_qa.jsonl"
    if not test_path.exists():
        return []
    rows = []
    with open(test_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    # Pick representative presets across qtypes
    presets = []
    for qt in ["single_attr", "detail_craft", "cross_compare", "unanswerable_oov", "unanswerable_detail"]:
        matches = [r for r in rows if r["qtype"] == qt]
        presets.extend(matches[:2])
    return presets


def highlight_citations(text: str) -> str:
    return re.sub(r"\[(QT\d+_c\d+)\]", r"`:blue[\[\1\]]`", text)


def main():
    st.title("🏺 基于 RAG 的青铜器文物知识智能问答系统")
    st.caption("数据来源：台北故宫博物院开放数据（500 件青铜器档案） | 检索：BM25 + BGE-small-zh + RRF + BGE-Reranker | 生成：DeepSeek")

    sys_obj = load_system()
    cfg = sys_obj["cfg"]
    presets = load_preset_questions()

    with st.sidebar:
        st.header("⚙️ 检索与对比设置")
        mode = st.radio("运行模式", ["多方法同屏对比", "单方法测试"], index=0)
        all_methods = list(sys_obj["retrievers"].keys())
        if mode == "多方法同屏对比":
            selected_methods = st.multiselect(
                "选择参与对比的方法",
                all_methods,
                default=["Direct LLM", "BM25-RAG", "Vector-RAG", "Hybrid+Rerank"],
            )
        else:
            single_m = st.selectbox("选择方法", all_methods, index=4)
            selected_methods = [single_m]

        top_k = st.slider("检索 Top-K", min_value=1, max_value=8, value=sys_obj["top_k"])
        st.divider()
        st.markdown(f"**当前知识库分块数**：`{len(sys_obj['chunk_map'])}`")
        st.markdown(f"**生成模型**：`{cfg['llm']['model']}` (T={cfg['llm']['temperature']})")

    # Preset selector
    preset_labels = ["（自定义输入问题）"] + [
        f"[{p['qid']} | {p['qtype']}] {p['question'][:45]}..." for p in presets
    ]
    chosen_idx = st.selectbox("快速选择典型测试题（含可回答与无答案拒答题）", range(len(preset_labels)), format_func=lambda i: preset_labels[i])

    default_q = presets[chosen_idx - 1]["question"] if chosen_idx > 0 else ""
    question = st.text_area("请输入青铜器文物相关问题：", value=default_q, height=85, placeholder="例如：请问某某青铜鼎的时代和纹饰特征是什么？")

    if chosen_idx > 0:
        p_info = presets[chosen_idx - 1]
        with st.expander("📌 查看该预设题标准参考答案与标注证据", expanded=False):
            st.markdown(f"- **题型**：`{p_info['qtype']}` | **是否可回答**：`{p_info['answerable']}`")
            st.markdown(f"- **参考答案**：{p_info['reference_answer']}")
            st.markdown(f"- **标准证据块**：`{p_info['gold_chunk_ids']}`")

    if st.button("🚀 开始检索与问答", type="primary", use_container_width=True):
        if not question.strip():
            st.warning("请先输入问题或选择一个预设测试题。")
            return
        if not selected_methods:
            st.warning("请至少选择一种方法。")
            return

        cols = st.columns(len(selected_methods))
        for col, m_label in zip(cols, selected_methods):
            m_code, retriever = sys_obj["retrievers"][m_label]
            with col:
                st.subheader(m_label)
                with st.spinner(f"{m_label} 推理中..."):
                    if retriever is not None:
                        retrieved_chunks = retriever.retrieve(question.strip(), top_k=top_k)
                    else:
                        retrieved_chunks = []
                    res = generate_answer(
                        client=sys_obj["client"],
                        question=question.strip(),
                        method=m_code,
                        retriever=retriever,
                        top_k=top_k,
                        max_context_chars=cfg["retrieval"]["max_context_chars"],
                        model=cfg["llm"]["model"],
                        temperature=cfg["llm"]["temperature"],
                        top_p=cfg["llm"]["top_p"],
                        max_tokens=cfg["llm"]["max_tokens"],
                    )

                is_ref = REFUSAL_PREFIX in res["answer"][:60]
                if is_ref:
                    st.warning("⚠️ **知识盲区拒答提示**：系统判定当前证据不足以确认答案。")

                st.markdown(highlight_citations(res["answer"]))
                st.caption(
                    f"⏱️ 耗时: `{res['latency_sec']:.2f}s` | "
                    f"🔤 Token: `{res['total_tokens']}` (in={res['prompt_tokens']}, out={res['completion_tokens']})"
                )

                if retrieved_chunks:
                    with st.expander(f"📚 检索证据溯源 (Top-{len(retrieved_chunks)})", expanded=False):
                        for rank, ch in enumerate(retrieved_chunks, start=1):
                            st.markdown(
                                f"**#{rank} `{ch['chunk_id']}`** — {ch['title']} ({ch['era']}) | 相关度: `{ch['score']:.4f}`"
                            )
                            st.text(ch["text"])
                            st.divider()


if __name__ == "__main__":
    main()
