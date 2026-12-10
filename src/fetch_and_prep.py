"""Fetch, filter, clean, normalize (Traditional->Simplified), and chunk
bronze artifact records from Hugging Face NPM dataset into a local RAG KB.
"""

import json
import os
import random
import re
from pathlib import Path
from typing import Any, Dict, List

import yaml
from datasets import load_dataset
from dotenv import load_dotenv
from opencc import OpenCC


def load_config(config_path: str = "configs/default.yaml") -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def clean_text(text: Any) -> str:
    if text is None:
        return ""
    s = str(text)
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"[\r\n\t]+", " ", s)
    s = re.sub(r"\s{2,}", " ", s)
    return s.strip()


def pick_field(row: Dict[str, Any], candidates: List[str]) -> str:
    for key in candidates:
        if key in row and row[key] is not None and str(row[key]).strip():
            return str(row[key]).strip()
    # Fallback: case-insensitive substring match
    lower_map = {k.lower(): k for k in row.keys()}
    for cand in candidates:
        cl = cand.lower()
        for lk, orig_k in lower_map.items():
            if cl in lk and row[orig_k] is not None and str(row[orig_k]).strip():
                return str(row[orig_k]).strip()
    return ""


def is_bronze_record(title: str, acc_no: str, category: str, desc: str) -> bool:
    cat_lower = category.lower()
    if any(tok in cat_lower for tok in ["銅", "铜", "bronze"]):
        return True
    if not category and any(tok in acc_no for tok in ["銅", "铜"]):
        return True
    return False


def split_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[。！？；\n])", text)
    return [p.strip() for p in parts if p.strip()]


def chunk_description(desc: str, chunk_size: int = 350, chunk_overlap: int = 60) -> List[str]:
    if len(desc) <= chunk_size:
        return [desc]

    sentences = split_sentences(desc)
    chunks: List[str] = []
    cur = ""

    for sent in sentences:
        # Handle unusually long single sentence without punctuation
        if len(sent) > chunk_size:
            if cur:
                chunks.append(cur.strip())
                cur = ""
            start = 0
            step = max(1, chunk_size - chunk_overlap)
            while start < len(sent):
                piece = sent[start : start + chunk_size].strip()
                if piece:
                    chunks.append(piece)
                if start + chunk_size >= len(sent):
                    break
                start += step
            continue

        if len(cur) + len(sent) <= chunk_size:
            cur += sent
        else:
            if cur:
                chunks.append(cur.strip())
            # Build overlap from the tail of previous chunk
            if chunk_overlap > 0 and chunks:
                tail = chunks[-1][-chunk_overlap:]
                # Align overlap to sentence boundary if possible
                m = re.search(r"[。！？；]\s*", tail)
                if m and m.end() < len(tail):
                    tail = tail[m.end() :]
                cur = (tail + sent) if len(tail) + len(sent) <= chunk_size else sent
            else:
                cur = sent

    if cur.strip():
        chunks.append(cur.strip())

    # Deduplicate consecutive identical chunks
    deduped = []
    for c in chunks:
        if c and (not deduped or deduped[-1] != c):
            deduped.append(c)
    return deduped


def main() -> None:
    load_dotenv()
    cfg = load_config()
    seed = cfg["seed"]
    data_cfg = cfg["data"]
    paths_cfg = cfg["paths"]

    Path("data").mkdir(parents=True, exist_ok=True)
    cc = OpenCC("t2s")

    dataset_name = data_cfg["hf_dataset"]
    print(f"Streaming dataset: {dataset_name} (HF_ENDPOINT={os.environ.get('HF_ENDPOINT', 'default')})")

    # Inspect dataset splits & features without downloading images
    try:
        ds = load_dataset(dataset_name, split="corpus", streaming=True)
    except ValueError:
        ds_dict = load_dataset(dataset_name, streaming=True)
        first_split = next(iter(ds_dict.keys()))
        print(f"Using available split: {first_split}")
        ds = ds_dict[first_split]
    # Remove image-like columns before iterating
    if hasattr(ds, "column_names") and ds.column_names:
        img_cols = [c for c in ds.column_names if "image" in c.lower() or "img" in c.lower() or "pic" in c.lower()]
        if img_cols:
            print(f"Removing image columns: {img_cols}")
            ds = ds.remove_columns(img_cols)

    raw_records: List[Dict[str, str]] = []
    seen_keys = set()
    first_printed = False
    total_scanned = 0

    for row in ds:
        total_scanned += 1
        if not first_printed:
            non_img_keys = {k: type(v).__name__ for k, v in row.items() if "image" not in k.lower()}
            print(f"First sample fields: {non_img_keys}")
            sample_preview = {k: (str(v)[:80] if v is not None else None) for k, v in row.items() if "image" not in k.lower()}
            print(f"First sample preview: {json.dumps(sample_preview, ensure_ascii=False)}")
            first_printed = True

        title = clean_text(pick_field(row, ["title", "品名", "artifact_name", "name", "Title"]))
        acc_no = clean_text(pick_field(row, ["accession_number", "典藏號", "典藏号", "id", "artifact_id", "register_id", "Identifier"]))
        era = clean_text(pick_field(row, ["era", "dynasty", "時代", "时代", "period", "date", "Dynasty"]))
        category = clean_text(pick_field(row, ["category", "類別", "类别", "type", "material", "分類", "分类", "Category"]))
        dimensions = clean_text(pick_field(row, ["dimensions", "size", "尺寸", "規格", "规格", "measurement", "Dimensions"]))
        desc = clean_text(pick_field(row, ["explanation", "description", "文物說明", "文物说明", "text", "content", "desc", "Explanation"]))

        if not is_bronze_record(title, acc_no, category, desc):
            continue

        # Convert Traditional -> Simplified Chinese
        title_s = cc.convert(title) or "未详"
        acc_no_s = cc.convert(acc_no) or "未详"
        era_s = cc.convert(era) or "未详"
        category_s = cc.convert(category) or "铜器"
        dimensions_s = cc.convert(dimensions) or "未详"
        desc_s = cc.convert(desc)

        if len(desc_s) < data_cfg["min_desc_chars"]:
            continue

        dedup_key = (acc_no_s, title_s, desc_s[:60])
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        raw_records.append(
            {
                "title": title_s,
                "accession_number": acc_no_s,
                "era": era_s,
                "category": category_s,
                "dimensions": dimensions_s,
                "description": desc_s,
            }
        )

    print(f"Total scanned: {total_scanned}, Bronze valid & deduped: {len(raw_records)}")

    if len(raw_records) < data_cfg["min_doc_count"]:
        raise RuntimeError(
            f"Only {len(raw_records)} bronze records found (< {data_cfg['min_doc_count']}). "
            "Check field mapping or dataset availability."
        )

    rng = random.Random(seed)
    target_n = data_cfg["target_doc_count"]
    if len(raw_records) > target_n:
        sampled = rng.sample(raw_records, target_n)
    else:
        sampled = list(raw_records)

    # Sort deterministically by accession_number + title before assigning QT IDs
    sampled.sort(key=lambda x: (x["accession_number"], x["title"]))

    docs_out = []
    chunks_out = []
    era_counts: Dict[str, int] = {}
    cat_counts: Dict[str, int] = {}

    for idx, rec in enumerate(sampled, start=1):
        doc_id = f"QT{idx:04d}"
        doc = {"doc_id": doc_id, **rec}
        docs_out.append(doc)

        era_counts[rec["era"]] = era_counts.get(rec["era"], 0) + 1
        cat_counts[rec["category"]] = cat_counts.get(rec["category"], 0) + 1

        meta_prefix = (
            f"【青铜器档案】品名：{rec['title']}|典藏号：{rec['accession_number']}|"
            f"时代：{rec['era']}|类别：{rec['category']}|尺寸：{rec['dimensions']}\n【文物说明】"
        )
        desc_chunks = chunk_description(
            rec["description"],
            chunk_size=data_cfg["chunk_size"],
            chunk_overlap=data_cfg["chunk_overlap"],
        )
        for c_idx, c_text in enumerate(desc_chunks, start=1):
            chunk_id = f"{doc_id}_c{c_idx:02d}"
            full_text = f"{meta_prefix}{c_text}"
            if not c_text.strip():
                continue
            chunks_out.append(
                {
                    "chunk_id": chunk_id,
                    "doc_id": doc_id,
                    "title": rec["title"],
                    "accession_number": rec["accession_number"],
                    "era": rec["era"],
                    "category": rec["category"],
                    "dimensions": rec["dimensions"],
                    "raw_text": c_text,
                    "text": full_text,
                }
            )

    with open(paths_cfg["kb_docs"], "w", encoding="utf-8") as f:
        for d in docs_out:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    with open(paths_cfg["kb_chunks"], "w", encoding="utf-8") as f:
        for c in chunks_out:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    avg_doc_len = sum(len(d["description"]) for d in docs_out) / max(1, len(docs_out))
    avg_chunk_len = sum(len(c["text"]) for c in chunks_out) / max(1, len(chunks_out))
    stats = {
        "source_dataset": dataset_name,
        "total_scanned": total_scanned,
        "total_bronze_filtered": len(raw_records),
        "num_docs": len(docs_out),
        "num_chunks": len(chunks_out),
        "avg_doc_desc_chars": round(avg_doc_len, 2),
        "avg_chunk_chars": round(avg_chunk_len, 2),
        "chunk_size": data_cfg["chunk_size"],
        "chunk_overlap": data_cfg["chunk_overlap"],
        "top_eras": dict(sorted(era_counts.items(), key=lambda x: -x[1])[:15]),
        "top_categories": dict(sorted(cat_counts.items(), key=lambda x: -x[1])[:15]),
    }
    with open(paths_cfg["kb_stats"], "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(f"Saved {len(docs_out)} docs to {paths_cfg['kb_docs']}")
    print(f"Saved {len(chunks_out)} chunks to {paths_cfg['kb_chunks']}")
    print(f"Saved stats to {paths_cfg['kb_stats']}")
    assert 300 <= len(docs_out) <= 1000, f"Unexpected doc count: {len(docs_out)}"
    assert all(c["text"].strip() for c in chunks_out), "Found empty chunk!"


if __name__ == "__main__":
    main()
