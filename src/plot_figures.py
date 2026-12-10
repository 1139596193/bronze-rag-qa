"""Generate high-DPI academic-style comparison & ablation figures (PNG)
with automatic Chinese font handling.
"""

from pathlib import Path

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml


def configure_chinese_font() -> None:
    candidates = ["Microsoft YaHei", "SimHei", "SimSun", "STSong", "PingFang SC", "Noto Sans CJK SC"]
    available = {f.name for f in fm.fontManager.ttflist}
    chosen = None
    for c in candidates:
        if c in available:
            chosen = c
            break
    if chosen:
        plt.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "white"


def plot_retrieval(df: pd.DataFrame, out_path: Path) -> None:
    rag_df = df[df["method"] != "Direct LLM"].copy()
    metrics = ["recall@1", "recall@3", "recall@5", "mrr"]
    labels = ["Recall@1", "Recall@3", "Recall@5", "MRR"]
    colors = ["#9ECAE1", "#6BAED6", "#3182BD", "#08519C"]

    x = np.arange(len(rag_df))
    width = 0.19

    fig, ax = plt.subplots(figsize=(8.8, 5.2), dpi=300)
    for i, (m, lbl, col) in enumerate(zip(metrics, labels, colors)):
        vals = rag_df[m].astype(float).values * 100
        bars = ax.bar(x + (i - 1.5) * width, vals, width, label=lbl, color=col, edgecolor="#1F3B4D", linewidth=0.5)
        for b in bars:
            h = b.get_height()
            ax.annotate(f"{h:.1f}", xy=(b.get_x() + b.get_width() / 2, h), xytext=(0, 3),
                        textcoords="offset points", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(rag_df["method"].tolist(), fontsize=10)
    ax.set_ylabel("百分比 (%)", fontsize=10.5)
    ax.set_ylim(0, 112)
    ax.set_title("青铜器知识库不同检索策略性能对比（测试集可回答样本）", fontsize=12, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#D0D7DE", ncol=4, loc="upper left")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_generation(df: pd.DataFrame, out_path: Path) -> None:
    metrics = ["answer_accuracy", "unanswerable_refusal_rate", "citation_accuracy", "evidence_support_rate"]
    labels = ["答案正确率", "无答案正确拒答率", "引用准确率", "证据支持率"]
    colors = ["#08519C", "#3182BD", "#6BAED6", "#9ECAE1"]

    x = np.arange(len(df))
    width = 0.19

    fig, ax = plt.subplots(figsize=(9.8, 5.4), dpi=300)
    for i, (m, lbl, col) in enumerate(zip(metrics, labels, colors)):
        vals = [float(v) * 100 if pd.notna(v) else 0.0 for v in df[m]]
        bars = ax.bar(x + (i - 1.5) * width, vals, width, label=lbl, color=col, edgecolor="#1F3B4D", linewidth=0.5)
        for b, raw_v in zip(bars, df[m]):
            if pd.isna(raw_v):
                continue
            h = b.get_height()
            ax.annotate(f"{h:.1f}", xy=(b.get_x() + b.get_width() / 2, h), xytext=(0, 3),
                        textcoords="offset points", ha="center", va="bottom", fontsize=7.2)

    ax.set_xticks(x)
    ax.set_xticklabels(df["method"].tolist(), fontsize=10)
    ax.set_ylabel("百分比 (%)", fontsize=10.5)
    ax.set_ylim(0, 114)
    ax.set_title("4+1 种方法在测试集上的生成端综合指标对比（注：Direct LLM 不涉及引用与证据指标）", fontsize=11.5, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#D0D7DE", ncol=4, loc="upper left")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_ablation(df_abl: pd.DataFrame, out_path: Path) -> None:
    topk_df = df_abl[df_abl["method"].str.startswith("Hybrid-RAG (Top-")].copy()
    topk_df = topk_df.sort_values("top_k")
    ks = topk_df["top_k"].astype(int).tolist()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.6), dpi=300)

    ax1.plot(ks, topk_df["answer_accuracy"] * 100, marker="o", linewidth=2, color="#08519C", label="答案正确率")
    ax1.plot(ks, topk_df["evidence_support_rate"] * 100, marker="s", linewidth=2, color="#3182BD", label="证据支持率")
    ax1.plot(ks, topk_df["unanswerable_refusal_rate"] * 100, marker="^", linewidth=2, linestyle="--", color="#6BAED6", label="无答案拒答率")
    ax1.set_xticks(ks)
    ax1.set_xlabel("检索数量 Top-K", fontsize=10)
    ax1.set_ylabel("百分比 (%)", fontsize=10)
    ax1.set_ylim(0, 108)
    ax1.set_title("(a) Top-K 对生成质量与拒答率的影响", fontsize=11, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=True, facecolor="white", edgecolor="#D0D7DE", fontsize=8.5)

    ax2_twin = ax2.twinx()
    l1 = ax2.plot(ks, topk_df["avg_total_tokens"], marker="o", linewidth=2, color="#08519C", label="平均总 Token 数")
    l2 = ax2_twin.plot(ks, topk_df["avg_latency_sec"], marker="D", linewidth=2, linestyle="--", color="#4292C6", label="平均单题耗时 (s)")
    ax2.set_xticks(ks)
    ax2.set_xlabel("检索数量 Top-K", fontsize=10)
    ax2.set_ylabel("平均总 Token 数", fontsize=10, color="#08519C")
    ax2_twin.set_ylabel("平均耗时 (秒)", fontsize=10, color="#4292C6")
    ax2.set_title("(b) Top-K 对 Token 成本与推理延迟的影响", fontsize=11, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2_twin.spines["top"].set_visible(False)
    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax2.legend(lines, labels, frameon=True, facecolor="white", edgecolor="#D0D7DE", fontsize=8.5, loc="upper left")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    configure_chinese_font()
    with open("configs/default.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    fig_dir = Path(cfg["paths"]["figures_dir"])
    fig_dir.mkdir(parents=True, exist_ok=True)

    df_sum = pd.read_csv(cfg["paths"]["metrics_summary"])
    df_abl = pd.read_csv(cfg["paths"]["ablation_results"])

    plot_retrieval(df_sum, fig_dir / "retrieval_comparison.png")
    plot_generation(df_sum, fig_dir / "generation_comparison.png")
    plot_ablation(df_abl, fig_dir / "ablation_topk.png")
    print(f"Generated 3 figures in {fig_dir}")


if __name__ == "__main__":
    main()
