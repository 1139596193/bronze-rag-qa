# 基于 RAG 的青铜器文物知识智能问答系统

《自然语言理解》研究生课程设计项目（题目 6：基于 RAG 的文物知识智能问答系统）。本项目围绕台北故宫博物院开放青铜器数据构建了纯 CPU 可运行的检索增强生成（RAG）智能问答系统，系统性对比了 **Direct LLM**、**BM25-RAG**、**Vector-RAG**、**Hybrid-RAG (RRF)** 与 **Hybrid+Rerank** 4+1 种技术路线，并提供证据溯源、知识盲区拒答与交互式原型系统。

## 1. 项目目录结构

```text
.
├── README.md                  # 项目说明、环境配置、复现命令与实验结果总表
├── requirements.txt           # 锁定依赖版本
├── .gitignore                 # 忽略 .env、缓存与模型文件
├── .env.example               # 环境变量模板
├── configs/default.yaml       # 统一超参数与路径配置
├── data/
│   ├── README_DATA.md         # 数据来源、开源许可、清洗规则与标注规范
│   ├── kb_docs.jsonl          # 清洗后的 500 条青铜器文档
│   ├── kb_chunks.jsonl        # 元数据前缀注入后的 507 个分块
│   ├── kb_stats.json          # 知识库统计信息
│   ├── dev_qa.jsonl           # 40 题开发集（含 6 题无答案）
│   ├── test_qa.jsonl          # 120 题测试集（含 18 题无答案）
│   └── qa_human_review.csv    # 人工审核复核 QA 核查表
├── src/
│   ├── fetch_and_prep.py      # 流式拉取数据、简繁转换、清洗与分块
│   ├── build_qa.py            # 文档级互斥划分与开发/测试 QA 构建及校验
│   ├── llm_client.py          # DeepSeek API 客户端封装与重试统计
│   ├── retrievers.py          # BM25 / Vector(FAISS) / Hybrid(RRF) / Reranker
│   ├── generator.py           # 统一 Prompt 模板与生成推理
│   ├── run_experiments.py     # 开发集调参 + 测试集 4+1 对比 + Top-K 消融
│   ├── evaluate.py            # 检索/生成全指标评测 + 错误案例抽取
│   └── plot_figures.py        # 学术风格对比与消融图表生成
├── app/
│   └── streamlit_app.py       # Streamlit 交互式原型系统
├── results/
│   ├── dev_tuning.json        # 开发集调参日志与冻结配置
│   ├── preds_*.jsonl          # 各方法在测试集上的完整原始预测日志
│   ├── metrics_summary.csv    # 4+1 方法最终核心指标汇总表
│   ├── ablation_results.csv   # Top-K 与 Rerank 消融实验结果表
│   ├── eval_human_audit.csv   # 生成端人工抽检复核表
│   ├── error_cases.md         # 8 个典型正误案例与数据污染分析
│   └── figures/               # 高清对比与消融图表 PNG
└── docs/
    └── report_draft.md        # 学术论文结构技术报告草稿
```

## 2. 环境配置与数据许可

### 2.1 环境安装（纯 CPU 可运行）
```bash
pip install -r requirements.txt
```
复制 `.env.example` 为 `.env` 并填入 DeepSeek API Key：
```env
DEEPSEEK_API_KEY=你的真实DeepSeek_Key
HF_ENDPOINT=https://hf-mirror.com
```

### 2.2 数据来源与许可
- **数据源**：Hugging Face `shunanhe/NPM-Artifact-Explanation-Benchmark`（源自台北故宫博物院开放数据 `https://digitalarchive.npm.gov.tw/opendata/`）。
- **使用许可**：遵循台北故宫博物院《政府资料开放授权条款-第1版》（OGDL-Taiwan-1.0 / 兼容 CC BY 4.0），用于学术研究与教学展示。

## 3. 一键复现命令

```bash
# 1. 构建 500 条青铜器知识库与分块
python src/fetch_and_prep.py

# 2. 构建开发集 (40题) 与测试集 (120题) 并导出人工核验表
python src/build_qa.py

# 3. 运行开发集调参、测试集 4+1 方法对比及 Top-K 消融实验
python src/run_experiments.py

# 4. 计算检索/生成全部指标、导出抽检表并抽取错误案例
python src/evaluate.py

# 5. 生成学术对比与消融图表
python src/plot_figures.py

# 6. 启动 Streamlit 交互原型系统
streamlit run app/streamlit_app.py
```

## 4. 测试集核心实验结果汇总（`results/metrics_summary.csv`）

冻结开发集最优配置：`top_k=3`，`rrf_k=40`，`bm25_weight=0.5`，`vector_weight=0.5`，生成模型 `deepseek-chat`（`temperature=0.0, top_p=1.0, max_tokens=512`）。

| 方法 | Top-K | Recall@1 | Recall@3 | Recall@5 | MRR | 答案正确率 | 无答案拒答率 | 引用准确率 | 证据支持率 | 平均耗时(s) | 平均Token |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Direct LLM | 0 | - | - | - | - | 0.98% | 50.00% | - | - | 2.2132 | 190.4 |
| BM25-RAG | 3 | 90.20% | **99.02%** | 99.02% | 0.9428 | **91.18%** | **100.00%** | 96.08% | 92.16% | 1.2745 | 785.6 |
| Vector-RAG | 3 | 87.25% | 95.10% | 97.06% | 0.9158 | 87.25% | **100.00%** | 93.14% | 88.24% | **1.1924** | **750.7** |
| Hybrid-RAG | 3 | 91.18% | 98.04% | 99.02% | 0.9480 | **91.18%** | **100.00%** | 95.10% | 91.18% | 1.3255 | 773.8 |
| Hybrid+Rerank | 3 | **93.14%** | **99.02%** | **100.00%** | **0.9600** | **91.18%** | **100.00%** | **97.06%** | **93.14%** | 1.7807 | 814.8 |
