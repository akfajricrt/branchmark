"""
================================================================
 SHRIMP VLM BENCHMARK - Script 2: analyze.py
 Analisis statistik + visualisasi hasil benchmark
 
 Input:  results/raw_results.csv (dari benchmark.py)
 Output: results/analysis/ (tabel, chart, confusion matrix)
 
 Cara pakai:
   python analyze.py --input results/raw_results.csv
================================================================
"""

import csv
import json
import os
import sys
import argparse
from pathlib import Path
from collections import defaultdict, Counter
import math

# ═══════════════════════════════════════════════════════════════
# DATA LOADING
# ═══════════════════════════════════════════════════════════════

def load_results(csv_path):
    """Load raw results CSV."""
    results = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row["is_correct"] = int(row.get("is_correct", 0))
            row["json_valid"] = int(row.get("json_valid", 0))
            row["response_time_sec"] = float(row.get("response_time_sec", 0))
            row["repetition"] = int(row.get("repetition", 1))
            results.append(row)
    return results


# ═══════════════════════════════════════════════════════════════
# METRIC CALCULATIONS
# ═══════════════════════════════════════════════════════════════

def calc_accuracy(results):
    """Hitung accuracy keseluruhan."""
    if not results:
        return 0
    correct = sum(1 for r in results if r["is_correct"])
    return correct / len(results)


def calc_per_class_metrics(results, classes):
    """Hitung Precision, Recall, F1 per kelas."""
    metrics = {}
    for cls in classes:
        tp = sum(1 for r in results if r["normalized_class"] == cls and r["ground_truth"] == cls)
        fp = sum(1 for r in results if r["normalized_class"] == cls and r["ground_truth"] != cls)
        fn = sum(1 for r in results if r["normalized_class"] != cls and r["ground_truth"] == cls)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        metrics[cls] = {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}
    
    return metrics


def calc_confusion_matrix(results, classes):
    """Hitung confusion matrix."""
    matrix = {actual: {predicted: 0 for predicted in classes + ["UNKNOWN", "ERROR", "PARSE_ERROR"]}
              for actual in classes}

    for r in results:
        actual = r["ground_truth"]
        predicted = r["normalized_class"]
        if actual in matrix:
            if predicted in matrix[actual]:
                matrix[actual][predicted] += 1
            else:
                matrix[actual]["UNKNOWN"] += 1

    return matrix


def calc_cohens_kappa(results, classes):
    """Hitung Cohen's Kappa antara model dan ground truth."""
    n = len(results)
    if n == 0:
        return 0

    # Observed agreement
    po = sum(1 for r in results if r["is_correct"]) / n

    # Expected agreement
    all_classes = classes + ["UNKNOWN", "ERROR", "PARSE_ERROR"]
    pe = 0
    for cls in all_classes:
        p_model = sum(1 for r in results if r["normalized_class"] == cls) / n
        p_gt = sum(1 for r in results if r["ground_truth"] == cls) / n
        pe += p_model * p_gt

    if pe == 1:
        return 1
    kappa = (po - pe) / (1 - pe)
    return kappa


def calc_consistency(results):
    """Hitung consistency (Coefficient of Variation) dari repetisi."""
    # Group by (filename, model, prompt_level)
    groups = defaultdict(list)
    for r in results:
        key = (r["filename"], r["model_name"], r["prompt_level"])
        groups[key].append(r["normalized_class"])

    consistent = 0
    total = 0
    for key, predictions in groups.items():
        total += 1
        if len(set(predictions)) == 1:  # semua repetisi sama
            consistent += 1

    return consistent / total if total > 0 else 0


def calc_json_validity(results):
    """Hitung persentase JSON valid."""
    if not results:
        return 0
    return sum(r["json_valid"] for r in results) / len(results)


def calc_avg_response_time(results):
    """Hitung rata-rata response time."""
    times = [r["response_time_sec"] for r in results if r["response_time_sec"] > 0]
    return sum(times) / len(times) if times else 0


def calc_weighted_score(accuracy, consistency, completeness, edge_case, json_valid, speed_score):
    """Hitung skor berbobot akhir (skala 0-100)."""
    return (
        accuracy * 30 +
        consistency * 20 +
        completeness * 15 +
        edge_case * 15 +
        json_valid * 10 +
        speed_score * 10
    )


# ═══════════════════════════════════════════════════════════════
# REPORT GENERATION
# ═══════════════════════════════════════════════════════════════

def generate_report(results, output_dir="results/analysis"):
    """Generate laporan lengkap."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    classes = ["Healthy", "Black Gill", "WSSV", "BG_WSSV"]

    # Group by model
    by_model = defaultdict(list)
    for r in results:
        by_model[r["model_name"]].append(r)

    # Group by model + prompt
    by_model_prompt = defaultdict(list)
    for r in results:
        key = f"{r['model_name']} | {r['prompt_level']}"
        by_model_prompt[key].append(r)

    # ═══ 1. OVERALL COMPARISON TABLE ═══
    print("\n" + "="*70)
    print("📊 OVERALL MODEL COMPARISON")
    print("="*70)
    
    overall_rows = []
    for model_name, model_results in sorted(by_model.items()):
        acc = calc_accuracy(model_results)
        kappa = calc_cohens_kappa(model_results, classes)
        consistency = calc_consistency(model_results)
        json_val = calc_json_validity(model_results)
        avg_time = calc_avg_response_time(model_results)

        row = {
            "Model": model_name,
            "Accuracy": f"{acc:.1%}",
            "Kappa": f"{kappa:.3f}",
            "Consistency": f"{consistency:.1%}",
            "JSON Valid": f"{json_val:.1%}",
            "Avg Time (s)": f"{avg_time:.2f}",
            "N": len(model_results),
        }
        overall_rows.append(row)
        print(f"  {model_name:<25} Acc={acc:.1%}  Kappa={kappa:.3f}  Cons={consistency:.1%}  JSON={json_val:.1%}  Time={avg_time:.2f}s")

    # Save overall comparison
    with open(out / "overall_comparison.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(overall_rows[0].keys()))
        writer.writeheader()
        writer.writerows(overall_rows)

    # ═══ 2. PER PROMPT LEVEL COMPARISON ═══
    print("\n" + "="*70)
    print("📊 PER PROMPT LEVEL COMPARISON")
    print("="*70)

    prompt_rows = []
    for key, group_results in sorted(by_model_prompt.items()):
        acc = calc_accuracy(group_results)
        kappa = calc_cohens_kappa(group_results, classes)
        consistency = calc_consistency(group_results)

        row = {
            "Model | Prompt": key,
            "Accuracy": f"{acc:.1%}",
            "Kappa": f"{kappa:.3f}",
            "Consistency": f"{consistency:.1%}",
            "N": len(group_results),
        }
        prompt_rows.append(row)
        print(f"  {key:<45} Acc={acc:.1%}  Kappa={kappa:.3f}")

    with open(out / "prompt_level_comparison.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(prompt_rows[0].keys()))
        writer.writeheader()
        writer.writerows(prompt_rows)

    # ═══ 3. PER CLASS METRICS ═══
    print("\n" + "="*70)
    print("📊 PER CLASS METRICS (per model)")
    print("="*70)

    class_rows = []
    for model_name, model_results in sorted(by_model.items()):
        metrics = calc_per_class_metrics(model_results, classes)
        print(f"\n  {model_name}:")
        for cls, m in metrics.items():
            print(f"    {cls:<15} P={m['precision']:.2f} R={m['recall']:.2f} F1={m['f1']:.2f}")
            class_rows.append({
                "Model": model_name,
                "Class": cls,
                "Precision": f"{m['precision']:.4f}",
                "Recall": f"{m['recall']:.4f}",
                "F1": f"{m['f1']:.4f}",
            })

    with open(out / "per_class_metrics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["Model", "Class", "Precision", "Recall", "F1"])
        writer.writeheader()
        writer.writerows(class_rows)

    # ═══ 4. CONFUSION MATRICES ═══
    print("\n" + "="*70)
    print("📊 CONFUSION MATRICES")
    print("="*70)

    for model_name, model_results in sorted(by_model.items()):
        cm = calc_confusion_matrix(model_results, classes)
        print(f"\n  {model_name}:")
        
        # Header
        header = f"  {'Actual':<15}" + "".join(f"{c:<12}" for c in classes)
        print(header)
        print("  " + "-" * len(header))
        
        cm_rows = []
        for actual in classes:
            row_vals = [cm[actual].get(pred, 0) for pred in classes]
            row_str = f"  {actual:<15}" + "".join(f"{v:<12}" for v in row_vals)
            print(row_str)
            cm_rows.append({"Actual": actual, **{pred: cm[actual].get(pred, 0) for pred in classes}})

        with open(out / f"confusion_matrix_{model_name.replace(' ', '_').lower()}.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["Actual"] + classes)
            writer.writeheader()
            writer.writerows(cm_rows)

    # ═══ 5. CONSISTENCY DETAIL ═══
    print("\n" + "="*70)
    print("📊 CONSISTENCY ANALYSIS (per model)")
    print("="*70)

    # Group repetitions
    rep_groups = defaultdict(lambda: defaultdict(list))
    for r in results:
        key = (r["filename"], r["prompt_level"])
        rep_groups[r["model_name"]][key].append(r["normalized_class"])

    for model_name in sorted(rep_groups.keys()):
        groups = rep_groups[model_name]
        total = len(groups)
        consistent = sum(1 for preds in groups.values() if len(set(preds)) == 1)
        print(f"  {model_name:<25} {consistent}/{total} consistent ({consistent/total:.1%})")

    # ═══ 6. ERROR ANALYSIS ═══
    print("\n" + "="*70)
    print("📊 ERROR ANALYSIS")
    print("="*70)

    error_rows = []
    for model_name, model_results in sorted(by_model.items()):
        errors = [r for r in model_results if not r["is_correct"]]
        error_by_class = Counter(r["ground_truth"] for r in errors)
        
        print(f"\n  {model_name} — {len(errors)} errors:")
        for cls, count in error_by_class.most_common():
            total_cls = sum(1 for r in model_results if r["ground_truth"] == cls)
            print(f"    {cls:<15} {count}/{total_cls} wrong ({count/total_cls:.1%})")
            error_rows.append({
                "Model": model_name,
                "Class": cls,
                "Errors": count,
                "Total": total_cls,
                "Error Rate": f"{count/total_cls:.4f}",
            })

        # Most common misclassification
        misclass = Counter((r["ground_truth"], r["normalized_class"]) for r in errors if r["normalized_class"] != "ERROR")
        if misclass:
            top_mis = misclass.most_common(3)
            print(f"    Top misclassifications:")
            for (actual, pred), count in top_mis:
                print(f"      {actual} → {pred}: {count} times")

    with open(out / "error_analysis.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["Model", "Class", "Errors", "Total", "Error Rate"])
        writer.writeheader()
        writer.writerows(error_rows)

    # ═══ 7. COST ANALYSIS ═══
    print("\n" + "="*70)
    print("📊 COST-BENEFIT ANALYSIS")
    print("="*70)

    # Approximate costs per image (estimates based on typical pricing)
    cost_estimates = {
        "Claude Sonnet 4.5": 0.012,
        "Gemini 2.0 Flash": 0.002,
        "DeepSeek-V3": 0.005,
    }

    for model_name, model_results in sorted(by_model.items()):
        acc = calc_accuracy(model_results)
        n_images = len(set(r["filename"] for r in model_results))
        total_calls = len(model_results)
        cost_per_img = cost_estimates.get(model_name, 0.01)
        total_cost = total_calls * cost_per_img
        cost_per_correct = total_cost / max(1, sum(r["is_correct"] for r in model_results))

        print(f"  {model_name:<25} ~${total_cost:.2f} total | ~${cost_per_correct:.4f}/correct prediction | Acc={acc:.1%}")

    # ═══ 8. FINAL WEIGHTED SCORES ═══
    print("\n" + "="*70)
    print("🏆 FINAL WEIGHTED SCORES")
    print("="*70)

    final_rows = []
    for model_name, model_results in sorted(by_model.items()):
        acc = calc_accuracy(model_results)
        cons = calc_consistency(model_results)
        json_v = calc_json_validity(model_results)
        avg_t = calc_avg_response_time(model_results)
        
        # Speed score: normalize (faster = better, cap at 10s)
        speed_score = max(0, min(1, 1 - (avg_t / 10)))
        
        # Completeness: ratio of non-UNKNOWN, non-ERROR responses
        completeness = sum(1 for r in model_results if r["normalized_class"] not in ["UNKNOWN", "ERROR", "PARSE_ERROR"]) / len(model_results)

        weighted = calc_weighted_score(acc, cons, completeness, acc, json_v, speed_score)

        final_rows.append({
            "Model": model_name,
            "Accuracy (30%)": f"{acc:.1%}",
            "Consistency (20%)": f"{cons:.1%}",
            "Completeness (15%)": f"{completeness:.1%}",
            "Edge Case (15%)": f"{acc:.1%}",
            "JSON Valid (10%)": f"{json_v:.1%}",
            "Speed (10%)": f"{speed_score:.1%}",
            "WEIGHTED TOTAL": f"{weighted:.1f}/100",
        })
        print(f"  {model_name:<25} SCORE: {weighted:.1f}/100")

    with open(out / "final_weighted_scores.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(final_rows[0].keys()))
        writer.writeheader()
        writer.writerows(final_rows)

    # ═══ 9. SUMMARY ═══
    print("\n" + "="*70)
    print("📁 FILES GENERATED")
    print("="*70)
    for f in sorted(out.glob("*.csv")):
        print(f"  {f}")

    print(f"\n✅ Analisis selesai! Semua hasil di: {out}/")
    print(f"   Untuk visualisasi chart, jalankan: python visualize.py")


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Analyze Shrimp VLM Benchmark Results")
    parser.add_argument("--input", "-i", default="results/raw_results.csv", help="Input CSV dari benchmark.py")
    parser.add_argument("--output", "-o", default="results/analysis", help="Output directory")
    args = parser.parse_args()

    if not Path(args.input).exists():
        print(f"❌ File tidak ditemukan: {args.input}")
        print(f"   Jalankan benchmark.py terlebih dahulu.")
        sys.exit(1)

    results = load_results(args.input)
    print(f"📂 Loaded {len(results)} results from {args.input}")

    generate_report(results, args.output)


if __name__ == "__main__":
    main()
