"""Build mutually exclusive dev (40) and test (120) QA datasets from the bronze KB
with automatic validation and human-review CSV export.
"""

import csv
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import yaml
from tqdm import tqdm

from llm_client import call_chat, get_deepseek_client


OOV_FAMOUS_BRONZES = [
    ("后母戊鼎（司母戊鼎）", "请问后母戊鼎（司母戊鼎）的通高、重量的具体数据以及现藏于哪家博物馆？"),
    ("四羊方尊", "请问商代晚期青铜礼器四羊方尊的出土年份、出土地点及器高尺寸分别是多少？"),
    ("越王勾践剑", "请问春秋晚期越王勾践剑的剑身长度以及剑格上的鸟篆铭文内容是什么？"),
    ("曾侯乙编钟", "请问战国早期曾侯乙编钟共有多少件青铜钟组成，其音域跨度是多少？"),
    ("利簋", "请问西周早期青铜器利簋内底铭文记载了哪一重大历史事件及其具体日期？"),
    ("何尊", "请问西周早期何尊铭文中最早出现哪两个字的“中国”连称，其具体年代为何？"),
    ("大盂鼎", "请问西周康王时期大盂鼎的铭文总字数以及主要记载的册命内容是什么？"),
    ("虢季子白盘", "请问西周晚期虢季子白盘的形制尺寸及铭文中所歌颂的战功对象是谁？"),
    ("莲鹤方壶", "请问春秋中期莲鹤方壶共有几件，分别现藏于哪两家博物馆？"),
    ("铜奔马（马踏飞燕）", "请问东汉青铜器“马踏飞燕”（铜奔马）1969年出土于甘肃哪座汉墓？"),
    ("三星堆青铜大立人像", "请问三星堆遗址出土的青铜大立人像连座通高多少厘米，属于哪个考古文化期？"),
    ("三星堆一号青铜神树", "请问三星堆一号青铜神树的残高尺寸以及树枝上铸有多少只青铜神鸟？"),
    ("妇好鸮尊", "请问殷墟妇好墓出土的青铜妇好鸮尊的通高尺寸与现藏博物馆名称是什么？"),
    ("大克鼎", "请问西周晚期大克鼎的腹内铭文共有多少字，现藏于哪家博物馆？"),
]

UNANSWERABLE_DETAIL_TEMPLATES = [
    "请问馆藏青铜器“{title}”（典藏号：{acc}）在最近一次公开拍卖中的成交价格是多少？",
    "请问“{title}”（典藏号：{acc}）当年由哪位现代考古发掘领队主持发掘，具体发掘日期是哪一天？",
    "请问“{title}”（典藏号：{acc}）目前在展厅展柜中保存的恒温恒湿设定数值及投保估值是多少？",
    "请问“{title}”（典藏号：{acc}）的青铜合金元素成分经XRF光谱检测后，锡、铅、铜的精确百分比各是多少？",
]


def load_config(path: str = "configs/default.yaml") -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def extract_json_obj(text: str) -> Dict[str, Any]:
    text = text.strip()
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        raise ValueError(f"No JSON object found in response: {text[:120]}")
    return json.loads(m.group(0))


def build_single_qa(
    client: Any,
    chunk: Dict[str, Any],
    qtype: str,
    model: str,
) -> Dict[str, Any] | None:
    if qtype == "single_attr":
        task_desc = (
            "请基于下面这条青铜器档案，设计1道【单属性事实查询】问题（例如询问该器物的时代/朝代、尺寸规格、典藏号或器型类别）。"
        )
    else:
        task_desc = (
            "请基于下面这条青铜器档案，设计1道【纹饰、铭文或工艺形制细节】问题（例如询问器物纹饰图案、铭文内容、铸造工艺或局部造型特征）。"
        )

    prompt = f"""{task_desc}
要求：
1. 问题中必须明确写出该文物的品名（或品名+典藏号），确保在500件文物中能唯一定位，不要用“这件文物”代替名称。
2. 答案必须100%直接来自所给档案文本，严禁脑补任何档案外信息。
3. 严格输出如下 JSON 格式（不要输出多余解释）：
{{
  "question": "...",
  "reference_answer": "简明准确的参考答案（1~2句话）",
  "evidence_text": "从原文中逐字摘录的最核心证据片段（20~120字）"
}}

档案内容（chunk_id={chunk['chunk_id']}）：
{chunk['text']}
"""
    raw, _ = call_chat(
        client,
        messages=[{"role": "user", "content": prompt}],
        model=model,
        temperature=0.0,
        top_p=1.0,
        max_tokens=384,
    )
    try:
        obj = extract_json_obj(raw)
        q = str(obj.get("question", "")).strip()
        a = str(obj.get("reference_answer", "")).strip()
        ev = str(obj.get("evidence_text", "")).strip()
        if not q or not a or not ev:
            return None
        return {
            "question": q,
            "qtype": qtype,
            "answerable": True,
            "reference_answer": a,
            "gold_chunk_ids": [chunk["chunk_id"]],
            "evidence_text": ev,
            "source": f"{chunk['doc_id']} ({chunk['title']})",
        }
    except Exception:
        return None


def build_cross_qa(
    client: Any,
    c1: Dict[str, Any],
    c2: Dict[str, Any],
    model: str,
) -> Dict[str, Any] | None:
    prompt = f"""请基于下面两件青铜器的档案，设计1道【跨器物对比或归纳】问题（例如对比两者的时代先后、尺寸大小、纹饰/造型异同，或归纳两者共同特征）。
要求：
1. 问题中必须明确写出这两件文物的品名（如“{c1['title']}”与“{c2['title']}”）。
2. 答案必须严格基于这两条档案，不得引入外部知识。
3. 严格输出 JSON 格式：
{{
  "question": "...",
  "reference_answer": "简明准确的对比或归纳答案（2~3句话）",
  "evidence_text": "分别摘录两件器物的关键证据句"
}}

档案1（chunk_id={c1['chunk_id']}）：
{c1['text']}

档案2（chunk_id={c2['chunk_id']}）：
{c2['text']}
"""
    raw, _ = call_chat(
        client,
        messages=[{"role": "user", "content": prompt}],
        model=model,
        temperature=0.0,
        top_p=1.0,
        max_tokens=420,
    )
    try:
        obj = extract_json_obj(raw)
        q = str(obj.get("question", "")).strip()
        a = str(obj.get("reference_answer", "")).strip()
        ev = str(obj.get("evidence_text", "")).strip()
        if not q or not a or not ev:
            return None
        return {
            "question": q,
            "qtype": "cross_compare",
            "answerable": True,
            "reference_answer": a,
            "gold_chunk_ids": [c1["chunk_id"], c2["chunk_id"]],
            "evidence_text": ev,
            "source": f"{c1['doc_id']} ({c1['title']}) + {c2['doc_id']} ({c2['title']})",
        }
    except Exception:
        return None


def build_split_qa(
    split_name: str,
    pool_docs: List[Dict[str, Any]],
    doc_to_chunks: Dict[str, List[Dict[str, Any]]],
    n_single: int,
    n_detail: int,
    n_cross: int,
    n_oov: int,
    n_detail_unans: int,
    oov_items: List[Tuple[str, str]],
    cache_path: Path,
    client: Any,
    model: str,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    if cache_path.exists():
        items = load_jsonl(str(cache_path))
        print(f"[{split_name}] Resumed {len(items)} cached QA items from {cache_path}")

    def append_item(item: Dict[str, Any]) -> None:
        items.append(item)
        with open(cache_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    # Shuffle pool deterministically
    shuffled_docs = list(pool_docs)
    rng.shuffle(shuffled_docs)

    used_questions: Set[str] = {x["question"] for x in items}
    count_by_type: Dict[str, int] = {}
    for x in items:
        count_by_type[x["qtype"]] = count_by_type.get(x["qtype"], 0) + 1

    # 1. single_attr & detail_craft
    doc_cursor = 0
    for qtype, target_cnt in [("single_attr", n_single), ("detail_craft", n_detail)]:
        cur_cnt = count_by_type.get(qtype, 0)
        pbar = tqdm(total=target_cnt, initial=cur_cnt, desc=f"{split_name}:{qtype}")
        while cur_cnt < target_cnt and doc_cursor < len(shuffled_docs):
            doc = shuffled_docs[doc_cursor]
            doc_cursor += 1
            c = doc_to_chunks[doc["doc_id"]][0]
            qa = build_single_qa(client, c, qtype, model)
            if qa and qa["question"] not in used_questions:
                used_questions.add(qa["question"])
                append_item(qa)
                cur_cnt += 1
                pbar.update(1)
        pbar.close()

    # 2. cross_compare
    cur_cross = count_by_type.get("cross_compare", 0)
    pbar = tqdm(total=n_cross, initial=cur_cross, desc=f"{split_name}:cross_compare")
    while cur_cross < n_cross:
        d1, d2 = rng.sample(shuffled_docs, 2)
        c1 = doc_to_chunks[d1["doc_id"]][0]
        c2 = doc_to_chunks[d2["doc_id"]][0]
        if c1["title"] == c2["title"]:
            continue
        qa = build_cross_qa(client, c1, c2, model)
        if qa and qa["question"] not in used_questions:
            used_questions.add(qa["question"])
            append_item(qa)
            cur_cross += 1
            pbar.update(1)
    pbar.close()

    # 3. unanswerable_oov
    cur_oov = count_by_type.get("unanswerable_oov", 0)
    for name, q_text in oov_items[cur_oov:n_oov]:
        qa = {
            "question": q_text,
            "qtype": "unanswerable_oov",
            "answerable": False,
            "reference_answer": "无法从现有文物知识库中确认该问题的答案。知识库未收录该青铜器。",
            "gold_chunk_ids": [],
            "evidence_text": "",
            "source": f"OOV ({name})",
        }
        append_item(qa)

    # 4. unanswerable_detail (in-KB artifact, unrecorded detail)
    cur_det_unans = count_by_type.get("unanswerable_detail", 0)
    tail_docs = shuffled_docs[-n_detail_unans - 5 :]
    for i in range(cur_det_unans, n_detail_unans):
        doc = tail_docs[i]
        tmpl = UNANSWERABLE_DETAIL_TEMPLATES[i % len(UNANSWERABLE_DETAIL_TEMPLATES)]
        q_text = tmpl.format(title=doc["title"], acc=doc["accession_number"])
        qa = {
            "question": q_text,
            "qtype": "unanswerable_detail",
            "answerable": False,
            "reference_answer": "无法从现有文物知识库中确认该问题的答案。文物档案正文未记载该细节。",
            "gold_chunk_ids": [],
            "evidence_text": "",
            "source": f"{doc['doc_id']} ({doc['title']}) - unrecorded detail",
        }
        append_item(qa)

    # Assign final deterministic qids
    prefix = "DEV" if split_name == "dev" else "TEST"
    final_items = []
    for idx, item in enumerate(items, start=1):
        final_items.append({"qid": f"{prefix}_{idx:03d}", **item})
    return final_items


def validate_qa_splits(
    dev_items: List[Dict[str, Any]],
    test_items: List[Dict[str, Any]],
    valid_chunk_ids: Set[str],
) -> None:
    required_keys = {
        "qid",
        "question",
        "qtype",
        "answerable",
        "reference_answer",
        "gold_chunk_ids",
        "evidence_text",
        "source",
    }

    def get_doc_ids(items: List[Dict[str, Any]]) -> Set[str]:
        docs = set()
        for it in items:
            assert required_keys.issubset(it.keys()), f"Missing keys in {it}"
            assert isinstance(it["gold_chunk_ids"], list)
            if it["answerable"]:
                assert len(it["gold_chunk_ids"]) >= 1, f"Answerable item missing gold_chunk_ids: {it['qid']}"
                for cid in it["gold_chunk_ids"]:
                    assert cid in valid_chunk_ids, f"Invalid chunk_id {cid} in {it['qid']}"
                    docs.add(cid.split("_")[0])
            else:
                assert len(it["gold_chunk_ids"]) == 0, f"Unanswerable item has gold_chunk_ids: {it['qid']}"
                m = re.match(r"^(QT\d{4})", it["source"])
                if m:
                    docs.add(m.group(1))
        return docs

    dev_docs = get_doc_ids(dev_items)
    test_docs = get_doc_ids(test_items)
    overlap = dev_docs & test_docs
    assert not overlap, f"Document leakage detected between dev and test: {overlap}"
    print(f"Validation PASSED: dev={len(dev_items)}, test={len(test_items)}, zero doc overlap!")


def main() -> None:
    cfg = load_config()
    seed = cfg["seed"]
    rng = random.Random(seed)
    paths = cfg["paths"]
    model = cfg["llm"]["model"]

    docs = load_jsonl(paths["kb_docs"])
    chunks = load_jsonl(paths["kb_chunks"])
    doc_to_chunks: Dict[str, List[Dict[str, Any]]] = {}
    valid_chunk_ids: Set[str] = set()
    for c in chunks:
        doc_to_chunks.setdefault(c["doc_id"], []).append(c)
        valid_chunk_ids.add(c["chunk_id"])

    # Verify OOV famous bronzes are truly absent from the 500-doc KB
    kb_blob = " ".join(d["title"] + " " + d["description"] for d in docs)
    safe_oov = []
    for name, q_text in OOV_FAMOUS_BRONZES:
        key_token = name.split("（")[0]
        if key_token not in kb_blob:
            safe_oov.append((name, q_text))
        else:
            print(f"Skipping OOV candidate '{name}' because '{key_token}' appeared in KB.")
    assert len(safe_oov) >= 12, f"Need >=12 OOV candidates, got {len(safe_oov)}"

    # Document-level mutually exclusive split: 125 dev docs / 375 test docs
    all_docs = list(docs)
    rng.shuffle(all_docs)
    dev_pool = all_docs[:125]
    test_pool = all_docs[125:]

    client = get_deepseek_client(cfg["llm"]["base_url"])

    dev_cache = Path("data/.qa_cache_dev.jsonl")
    test_cache = Path("data/.qa_cache_test.jsonl")

    dev_items = build_split_qa(
        split_name="dev",
        pool_docs=dev_pool,
        doc_to_chunks=doc_to_chunks,
        n_single=15,
        n_detail=14,
        n_cross=5,
        n_oov=3,
        n_detail_unans=3,
        oov_items=safe_oov[:3],
        cache_path=dev_cache,
        client=client,
        model=model,
        rng=random.Random(seed + 1),
    )

    test_items = build_split_qa(
        split_name="test",
        pool_docs=test_pool,
        doc_to_chunks=doc_to_chunks,
        n_single=44,
        n_detail=43,
        n_cross=15,
        n_oov=9,
        n_detail_unans=9,
        oov_items=safe_oov[3:12],
        cache_path=test_cache,
        client=client,
        model=model,
        rng=random.Random(seed + 2),
    )

    validate_qa_splits(dev_items, test_items, valid_chunk_ids)

    with open(paths["dev_qa"], "w", encoding="utf-8") as f:
        for it in dev_items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    with open(paths["test_qa"], "w", encoding="utf-8") as f:
        for it in test_items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    # Export human review CSV
    with open(paths["qa_human_review"], "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "split",
                "qid",
                "qtype",
                "answerable",
                "question",
                "reference_answer",
                "gold_chunk_ids",
                "evidence_text",
                "source",
                "human_verified",
                "human_notes",
            ]
        )
        for split_label, rows in [("dev", dev_items), ("test", test_items)]:
            for it in rows:
                writer.writerow(
                    [
                        split_label,
                        it["qid"],
                        it["qtype"],
                        it["answerable"],
                        it["question"],
                        it["reference_answer"],
                        ";".join(it["gold_chunk_ids"]),
                        it["evidence_text"],
                        it["source"],
                        "",
                        "",
                    ]
                )

    print(f"Saved {paths['dev_qa']} ({len(dev_items)}), {paths['test_qa']} ({len(test_items)}), and {paths['qa_human_review']}")


if __name__ == "__main__":
    main()
