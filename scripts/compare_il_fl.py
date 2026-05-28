"""
Compare IL Baseline vs FL strategies — generate comparison CSV and summary.

Reads results from:
  - results/il_baseline_training_summary.csv
  - results/fl_{strategy}_summary.csv
  - results/fl_{strategy}_training.csv

Produces:
  - results/comparison_il_vs_fl.csv   (per-model best ADE across all methods)
  - results/comparison_rounds.csv     (per-round ADE for all strategies)

Usage:
    python scripts/compare_il_fl.py
"""

import csv
import os
import sys

PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

MODELS = ["TCP", "TransFuser", "InterFuser", "LAV", "ReasonNet", "VAD", "UniAD"]
STRATEGIES = ["fedavg", "fedprox", "scaffold", "fedmd", "feddf"]


def load_il_baseline() -> dict[str, dict]:
    """Load IL baseline summary."""
    path = os.path.join(RESULTS_DIR, "il_baseline_training_summary.csv")
    result = {}
    if not os.path.exists(path):
        print(f"WARNING: {path} not found")
        return result
    with open(path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            result[row["model"]] = {
                "best_val_loss": float(row["best_val_loss"]),
                "best_ade_m": float(row["best_ade_m"]),
                "best_epoch": int(row["best_epoch"]),
                "params_M": float(row["params_M"]),
            }
    return result


def load_fl_summary(strategy: str) -> dict[str, dict]:
    """Load FL strategy summary."""
    path = os.path.join(RESULTS_DIR, f"fl_{strategy}_summary.csv")
    result = {}
    if not os.path.exists(path):
        return result
    with open(path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            result[row["model"]] = {
                "best_ade_m": float(row["best_ade_m"]),
                "best_round": int(row["best_round"]),
                "total_rounds": int(row["total_rounds"]),
            }
    return result


def load_fl_rounds(strategy: str) -> list[dict]:
    """Load per-round training data for a strategy."""
    path = os.path.join(RESULTS_DIR, f"fl_{strategy}_training.csv")
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def generate_comparison_csv():
    """Generate main comparison table: IL baseline vs all FL strategies."""
    il = load_il_baseline()

    # Collect all FL results
    fl_results = {}
    for strategy in STRATEGIES:
        summary = load_fl_summary(strategy)
        if summary:
            fl_results[strategy] = summary

    if not il and not fl_results:
        print("No results found.")
        return

    # ── Per-model comparison CSV ──────────────────────────────
    out_path = os.path.join(RESULTS_DIR, "comparison_il_vs_fl.csv")

    fieldnames = ["model", "params_M", "il_baseline_ade"]
    for s in STRATEGIES:
        if s in fl_results:
            fieldnames.extend([f"fl_{s}_ade", f"fl_{s}_best_round"])

    # Add delta columns
    for s in STRATEGIES:
        if s in fl_results:
            fieldnames.append(f"fl_{s}_delta")

    # Add best FL column
    fieldnames.extend(["best_fl_strategy", "best_fl_ade", "improvement"])

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for model in MODELS:
            row = {"model": model}

            # IL baseline
            if model in il:
                row["params_M"] = f"{il[model]['params_M']:.1f}"
                row["il_baseline_ade"] = f"{il[model]['best_ade_m']:.2f}"
                il_ade = il[model]["best_ade_m"]
            else:
                row["params_M"] = ""
                row["il_baseline_ade"] = ""
                il_ade = None

            # FL strategies
            best_fl_ade = float("inf")
            best_fl_strategy = ""

            for s in STRATEGIES:
                if s not in fl_results:
                    continue
                if model in fl_results[s]:
                    fl_ade = fl_results[s][model]["best_ade_m"]
                    fl_round = fl_results[s][model]["best_round"]
                    row[f"fl_{s}_ade"] = f"{fl_ade:.2f}"
                    row[f"fl_{s}_best_round"] = str(fl_round)

                    # Delta from IL baseline
                    if il_ade is not None:
                        delta = fl_ade - il_ade
                        row[f"fl_{s}_delta"] = f"{delta:+.2f}"
                    else:
                        row[f"fl_{s}_delta"] = ""

                    if fl_ade < best_fl_ade:
                        best_fl_ade = fl_ade
                        best_fl_strategy = s

            if best_fl_strategy:
                row["best_fl_strategy"] = best_fl_strategy
                row["best_fl_ade"] = f"{best_fl_ade:.2f}"
                if il_ade is not None:
                    improvement = il_ade - best_fl_ade
                    row["improvement"] = f"{improvement:+.2f}"
                else:
                    row["improvement"] = ""

            writer.writerow(row)

    print(f"Comparison saved: {out_path}")

    # ── Per-round ADE tracking CSV ────────────────────────────
    rounds_path = os.path.join(RESULTS_DIR, "comparison_rounds.csv")
    round_fieldnames = ["round", "strategy"]
    for model in MODELS:
        round_fieldnames.append(f"{model}_ade")

    all_round_rows = []
    for strategy in STRATEGIES:
        rounds = load_fl_rounds(strategy)
        for rdata in rounds:
            rrow = {
                "round": rdata.get("round", ""),
                "strategy": strategy,
            }
            for model in MODELS:
                key = f"{model}_ade"
                rrow[f"{model}_ade"] = rdata.get(key, "")
            all_round_rows.append(rrow)

    if all_round_rows:
        with open(rounds_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=round_fieldnames)
            writer.writeheader()
            for rrow in all_round_rows:
                writer.writerow(rrow)
        print(f"Round-by-round: {rounds_path}")

    # ── Print summary table ───────────────────────────────────
    print("\n" + "=" * 90)
    print("IL Baseline vs FL Strategies — ADE (m) Comparison")
    print("=" * 90)

    header = f"{'Model':<12} {'Params':>7} {'IL Base':>8}"
    for s in STRATEGIES:
        if s in fl_results:
            header += f" {s:>10}"
    header += f" {'Best FL':>10} {'Delta':>7}"
    print(header)
    print("-" * len(header))

    for model in MODELS:
        line = f"{model:<12}"
        if model in il:
            line += f" {il[model]['params_M']:>6.1f}M"
            line += f" {il[model]['best_ade_m']:>7.2f}m"
            il_ade = il[model]["best_ade_m"]
        else:
            line += f" {'':>7} {'':>8}"
            il_ade = None

        best_fl = float("inf")
        for s in STRATEGIES:
            if s in fl_results and model in fl_results[s]:
                ade = fl_results[s][model]["best_ade_m"]
                line += f" {ade:>9.2f}m"
                best_fl = min(best_fl, ade)
            elif s in fl_results:
                line += f" {'':>10}"

        if best_fl < float("inf"):
            line += f" {best_fl:>9.2f}m"
            if il_ade is not None:
                delta = best_fl - il_ade
                sign = "+" if delta >= 0 else ""
                line += f" {sign}{delta:>5.2f}m"
        print(line)

    print("=" * len(header))
    print("(negative delta = FL improved over IL baseline)")


if __name__ == "__main__":
    generate_comparison_csv()
