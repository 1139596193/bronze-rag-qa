"""Retrievers for the Bronze Artifact RAG QA System:
- BM25Retriever (jieba + BM25Okapi)
- VectorRetriever (BAAI/bge-small-zh-v1.5 + FAISS IndexFlatIP on CPU)
- HybridRetriever (BM25 + Vector fused via Reciprocal Rank Fusion)
- HybridRerankRetriever (Hybrid Top-15 + BAAI/bge-reranker-base)
"""

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import faiss
import jieba
import numpy as np
from dotenv import load_dotenv
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer


def load_chunks(chunks_path: str) -> List[Dict[str, Any]]:
    chunks: List[Dict[str, Any]] = []
    with open(chunks_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


def tokenize_zh(text: str) -> List[str]:
    tokens = jieba.lcut(text)
    return [t.strip() for t in tokens if t.strip() and not re.fullmatch(r"[\W_]+", t)]


class BM25Retriever:
    def __init__(self, chunks: List[Dict[str, Any]]):
        self.chunks = chunks
        self.tokenized_corpus = [tokenize_zh(c["text"]) for c in chunks]
        self.bm25 = BM25Okapi(self.tokenized_corpus)

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        q_tokens = tokenize_zh(query)
        scores = self.bm25.get_scores(q_tokens)
        top_indices = np.argsort(scores)[::-1][:top_k]
        results = []
        for idx in top_indices:
            c = dict(self.chunks[int(idx)])
            c["score"] = float(scores[int(idx)])
            results.append(c)
        return results


class VectorRetriever:
    def __init__(
        self,
        chunks: List[Dict[str, Any]],
        model_name: str = "BAAI/bge-small-zh-v1.5",
        query_prefix: str = "为这个句子生成表示以用于检索相关文章：",
        cache_dir: str = ".cache",
    ):
        load_dotenv()
        self.chunks = chunks
        self.model_name = model_name
        self.query_prefix = query_prefix
        self.model = SentenceTransformer(model_name, device="cpu")

        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        safe_name = model_name.replace("/", "_")
        emb_cache = Path(cache_dir) / f"{safe_name}_embs_{len(chunks)}.npy"

        if emb_cache.exists():
            embs = np.load(emb_cache)
        else:
            texts = [c["text"] for c in chunks]
            embs = self.model.encode(
                texts,
                batch_size=32,
                show_progress_bar=True,
                normalize_embeddings=True,
                convert_to_numpy=True,
            ).astype("float32")
            np.save(emb_cache, embs)

        self.embeddings = embs.astype("float32")
        dim = self.embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(self.embeddings)

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        q_text = f"{self.query_prefix}{query}" if self.query_prefix else query
        q_emb = self.model.encode(
            [q_text],
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype("float32")
        scores, indices = self.index.search(q_emb, top_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            c = dict(self.chunks[int(idx)])
            c["score"] = float(score)
            results.append(c)
        return results


class HybridRetriever:
    def __init__(
        self,
        bm25_retriever: BM25Retriever,
        vector_retriever: VectorRetriever,
        rrf_k: int = 60,
        bm25_weight: float = 0.5,
        vector_weight: float = 0.5,
    ):
        self.bm25 = bm25_retriever
        self.vector = vector_retriever
        self.rrf_k = rrf_k
        self.bm25_weight = bm25_weight
        self.vector_weight = vector_weight
        self.chunk_map = {c["chunk_id"]: c for c in bm25_retriever.chunks}

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        rrf_k: Optional[int] = None,
        bm25_weight: Optional[float] = None,
        vector_weight: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        k_val = self.rrf_k if rrf_k is None else rrf_k
        w_bm25 = self.bm25_weight if bm25_weight is None else bm25_weight
        w_vec = self.vector_weight if vector_weight is None else vector_weight

        recall_n = max(25, top_k * 4)
        bm25_res = self.bm25.retrieve(query, top_k=recall_n)
        vec_res = self.vector.retrieve(query, top_k=recall_n)

        fused_scores: Dict[str, float] = {}
        for rank, item in enumerate(bm25_res, start=1):
            cid = item["chunk_id"]
            fused_scores[cid] = fused_scores.get(cid, 0.0) + w_bm25 / (k_val + rank)
        for rank, item in enumerate(vec_res, start=1):
            cid = item["chunk_id"]
            fused_scores[cid] = fused_scores.get(cid, 0.0) + w_vec / (k_val + rank)

        sorted_cids = sorted(fused_scores.items(), key=lambda x: -x[1])[:top_k]
        results = []
        for cid, sc in sorted_cids:
            c = dict(self.chunk_map[cid])
            c["score"] = float(sc)
            results.append(c)
        return results


class HybridRerankRetriever:
    def __init__(
        self,
        hybrid_retriever: HybridRetriever,
        reranker_model: str = "BAAI/bge-reranker-base",
        candidate_k: int = 15,
    ):
        load_dotenv()
        self.hybrid = hybrid_retriever
        self.candidate_k = candidate_k
        self.reranker = CrossEncoder(reranker_model, device="cpu")

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        cand_n = max(self.candidate_k, top_k)
        candidates = self.hybrid.retrieve(query, top_k=cand_n)
        if not candidates:
            return []
        pairs = [[query, c["text"]] for c in candidates]
        scores = self.reranker.predict(pairs, batch_size=16, show_progress_bar=False)
        scored = []
        for c, sc in zip(candidates, scores):
            item = dict(c)
            item["score"] = float(sc)
            scored.append(item)
        scored.sort(key=lambda x: -x["score"])
        return scored[:top_k]
