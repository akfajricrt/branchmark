"""
================================================================
 SHRIMP VLM BENCHMARK - Script 3: visualize.py
 Generate semua chart untuk paper
 
 Input:  results/analysis/*.csv
 Output: results/charts/*.png
 
 Cara pakai:
   pip install matplotlib seaborn pandas numpy
   python visualize.py
================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys

# Style
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.dpi": 300,
})
sns.set_palette("Set2")

CHART_DIR = Path("results/charts")
ANALYSIS_DIR = Path("results/analysis")


def chart_overall_accuracy():
    """Bar chart: accuracy per model."""
    df = pd.read_csv(ANALYSIS_DIR / "overall_comparison.csv")
    df["Accuracy_num"] = df["Accuracy"].str.rstrip("%").astype(float) / 100

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(df["Model"], df["Accuracy_num"], color=sns.color_palette("Set2", len(df)))
    ax.set_ylabel("Accuracy")
    ax.set_title("Overall Accuracy Comparison")
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    
    for bar, val in zip(bars, df["Accuracy_num"]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
                f"{val:.1%}", ha="center", fontweight="bold")

    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(CHART_DIR / "overall_accuracy.png")
    plt.close()
    print("  ✅ overall_accuracy.png")


def chart_prompt_level_comparison():
    """Grouped bar chart: accuracy per model per prompt level."""
    df = pd.read_csv(ANALYSIS_DIR / "prompt_level_comparison.csv")
    df[["Model", "Prompt"]] = df["Model | Prompt"].str.split(" \\| ", expand=True)
    df["Accuracy_num"] = df["Accuracy"].str.rstrip("%").astype(float) / 100

    fig, ax = plt.subplots(figsize=(10, 6))
    pivot = df.pivot(index="Model", columns="Prompt", values="Accuracy_num")
    pivot.plot(kind="bar", ax=ax, width=0.75)
    
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy by Prompt Level (ShrimpCoT Framework)")
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    ax.legend(title="Prompt Level", bbox_to_anchor=(1.02, 1), loc="upper left")
    
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(CHART_DIR / "prompt_level_comparison.png")
    plt.close()
    print("  ✅ prompt_level_comparison.png")


def chart_per_class_f1():
    """Heatmap: F1 score per model per class."""
    df = pd.read_csv(ANALYSIS_DIR / "per_class_metrics.csv")
    df["F1"] = df["F1"].astype(float)
    
    pivot = df.pivot(index="Model", columns="Class", values="F1")

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.heatmap(pivot, annot=True, fmt=".2f", cmap="YlGnBu", vmin=0, vmax=1, ax=ax)
    ax.set_title("F1 Score per Model per Disease Class")
    plt.tight_layout()
    plt.savefig(CHART_DIR / "per_class_f1_heatmap.png")
    plt.close()
    print("  ✅ per_class_f1_heatmap.png")


def chart_confusion_matrices():
    """Confusion matrices per model."""
    classes = ["Healthy", "Black Gill", "WSSV", "BG_WSSV"]
    
    cm_files = list(ANALYSIS_DIR.glob("confusion_matrix_*.csv"))
    if not cm_files:
        print("  ⏭️  No confusion matrix files found")
        return

    n_models = len(cm_files)
    fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 4))
    if n_models == 1:
        axes = [axes]

    for ax, cm_file in zip(axes, sorted(cm_files)):
        df = pd.read_csv(cm_file, index_col="Actual")
        model_name = cm_file.stem.replace("confusion_matrix_", "").replace("_", " ").title()
        
        # Only keep disease classes columns
        cols = [c for c in df.columns if c in classes]
        df_plot = df[cols]

        sns.heatmap(df_plot, annot=True, fmt="d", cmap="Blues", ax=ax)
        ax.set_title(model_name)
        ax.set_ylabel("Actual")
        ax.set_xlabel("Predicted")

    plt.suptitle("Confusion Matrices", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(CHART_DIR / "confusion_matrices.png")
    plt.close()
    print("  ✅ confusion_matrices.png")


def chart_response_time():
    """Box plot: response time per model."""
    raw_path = Path("results/raw_results.csv")
    if not raw_path.exists():
        print("  ⏭️  No raw results found for response time chart")
        return

    df = pd.read_csv(raw_path)
    df = df[df["response_time_sec"] > 0]

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=df, x="model_name", y="response_time_sec", ax=ax, palette="Set2")
    ax.set_ylabel("Response Time (seconds)")
    ax.set_xlabel("Model")
    ax.set_title("Response Time Distribution")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(CHART_DIR / "response_time_boxplot.png")
    plt.close()
    print("  ✅ response_time_boxplot.png")


def chart_weighted_scores():
    """Radar chart: weighted scores per model."""
    df = pd.read_csv(ANALYSIS_DIR / "final_weighted_scores.csv")

    categories = ["Accuracy (30%)", "Consistency (20%)", "Completeness (15%)", 
                   "Edge Case (15%)", "JSON Valid (10%)", "Speed (10%)"]
    
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
    angles += angles[:1]  # close polygon

    colors = sns.color_palette("Set2", len(df))

    for idx, (_, row) in enumerate(df.iterrows()):
        values = []
        for cat in categories:
            val_str = row[cat].rstrip("%")
            values.append(float(val_str) / 100)
        values += values[:1]

        ax.plot(angles, values, 'o-', linewidth=2, label=row["Model"], color=colors[idx])
        ax.fill(angles, values, alpha=0.15, color=colors[idx])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([c.split(" (")[0] for c in categories], size=10)
    ax.set_ylim(0, 1)
    ax.set_title("Weighted Score Comparison (Radar)", size=13, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
    
    plt.tight_layout()
    plt.savefig(CHART_DIR / "radar_weighted_scores.png")
    plt.close()
    print("  ✅ radar_weighted_scores.png")


def chart_error_analysis():
    """Bar chart: error rate per class per model."""
    df = pd.read_csv(ANALYSIS_DIR / "error_analysis.csv")
    df["Error_Rate"] = df["Error Rate"].astype(float)

    fig, ax = plt.subplots(figsize=(10, 5))
    pivot = df.pivot(index="Class", columns="Model", values="Error_Rate")
    pivot.plot(kind="bar", ax=ax, width=0.75)

    ax.set_ylabel("Error Rate")
    ax.set_title("Error Rate per Disease Class per Model")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    ax.legend(title="Model", bbox_to_anchor=(1.02, 1), loc="upper left")
    
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(CHART_DIR / "error_rate_by_class.png")
    plt.close()
    print("  ✅ error_rate_by_class.png")


def main():
    CHART_DIR.mkdir(parents=True, exist_ok=True)

    if not ANALYSIS_DIR.exists():
        print(f"❌ Analysis directory not found: {ANALYSIS_DIR}")
        print(f"   Jalankan analyze.py terlebih dahulu.")
        sys.exit(1)

    print("📊 Generating charts...\n")

    chart_overall_accuracy()
    chart_prompt_level_comparison()
    chart_per_class_f1()
    chart_confusion_matrices()
    chart_response_time()
    chart_weighted_scores()
    chart_error_analysis()

    print(f"\n✅ Semua chart disimpan di: {CHART_DIR}/")
    print("   Chart ini bisa langsung dipakai di paper.")


if __name__ == "__main__":
    main()
