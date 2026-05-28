"""
Heterogeneous Autonomous Vehicle Federated Learning - Final Experiment

AdaFed (Adaptive Selective FL) 학습 및 IL/FL 전략 비교 결과 생성.

AdaFed 핵심:
  - Tier별 최적 FL 전략 적용 (SCAFFOLD/FedAvg/FedProx)
  - Soft Alpha Blending: w_new = alpha * w_avg + (1-alpha) * w_local
  - Validation-Based Rollback: ADE 악화 시 이전 가중치 복원
  - Alpha Adaptation: 성공 시 alpha 증가, 실패 시 감소

사용법:
    python Final.py                    # AdaFed 학습 (10 라운드) + 비교
    python Final.py --skip-training    # 학습 건너뛰고 기존 결과 비교만
    python Final.py --rounds 5         # 라운드 수 조정
"""

import argparse
import csv
import logging
import os
import sys
import time

# ── 경로 설정 ─────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

CARLA_PYTHON_API = os.path.join(
    PROJECT_ROOT, "CARLA_0.9.16", "PythonAPI", "carla"
)
sys.path.insert(0, CARLA_PYTHON_API)

import torch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

ALL_MODELS = [
    "TCP", "TransFuser", "InterFuser", "LAV",
    "ReasonNet", "VAD", "UniAD",
]

ALL_STRATEGIES = [
    "il_baseline", "fl_fedavg", "fl_fedprox",
    "fl_scaffold", "fl_fedmd", "fl_feddf", "fl_adafed",
]


def train_adafed(args, device):
    """AdaFed FL 학습 실행."""
    # train_fl.py의 함수들을 import (모델 빌드, 클라이언트 생성 등 재활용)
    from scripts.train_fl import build_clients, run_strategy

    log.info("=" * 60)
    log.info("AdaFed FL Training")
    log.info("Rounds: %d, Local Epochs: %d, LR: %s",
             args.rounds, args.local_epochs, args.lr)
    log.info("Alpha: init=%.2f, mu=%.3f", args.alpha_init, args.mu)
    log.info("=" * 60)

    t0 = time.time()
    history = run_strategy("adafed", args, device)
    total_min = (time.time() - t0) / 60

    log.info("AdaFed training complete: %.1f min", total_min)
    return history


def load_results():
    """기존 FL 학습 결과 CSV 파일들에서 ADE 로드."""
    results = {model: {} for model in ALL_MODELS}

    # IL baseline
    il_path = os.path.join(PROJECT_ROOT, "results", "il_baseline_training_summary.csv")
    if os.path.exists(il_path):
        with open(il_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                model = row["model"]
                if model in results:
                    results[model]["il_baseline"] = float(row["best_ade_m"])

    # FL 전략별 결과
    strategy_files = {
        "fl_fedavg": "fl_fedavg_summary.csv",
        "fl_fedprox": "fl_fedprox_summary.csv",
        "fl_scaffold": "fl_scaffold_summary.csv",
        "fl_fedmd": "fl_fedmd_summary.csv",
        "fl_feddf": "fl_feddf_summary.csv",
        "fl_adafed": "fl_adafed_summary.csv",
    }

    for strategy_key, filename in strategy_files.items():
        csv_path = os.path.join(PROJECT_ROOT, "results", filename)
        if not os.path.exists(csv_path):
            log.warning("  %s not found, skipping", filename)
            continue
        with open(csv_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                model = row["model"]
                if model in results:
                    results[model][strategy_key] = float(row["best_ade_m"])

    return results


def print_comparison(results):
    """비교 테이블 출력."""
    print("\n" + "=" * 100)
    print("IL Baseline vs FL Strategies - ADE (m) Comparison")
    print("=" * 100)

    header = f"{'Model':<14}"
    for s in ALL_STRATEGIES:
        label = s.replace("fl_", "").replace("il_", "IL ")
        header += f"{label:>10}"
    header += f"{'Best FL':>10}  {'Strategy':>10}"
    print(header)
    print("-" * 100)

    for model in ALL_MODELS:
        row = f"{model:<14}"
        il_ade = results[model].get("il_baseline", None)
        best_fl_ade = float("inf")
        best_fl_strategy = "-"

        for s in ALL_STRATEGIES:
            ade = results[model].get(s, None)
            if ade is not None:
                row += f"{ade:>10.2f}"
                # FL 전략만 비교 (il_baseline 제외)
                if s != "il_baseline" and ade < best_fl_ade:
                    best_fl_ade = ade
                    best_fl_strategy = s.replace("fl_", "")
            else:
                row += f"{'N/A':>10}"

        if best_fl_ade < float("inf"):
            row += f"{best_fl_ade:>10.2f}  {best_fl_strategy:>10}"
        else:
            row += f"{'N/A':>10}  {'N/A':>10}"

        print(row)

    print("-" * 100)

    # AdaFed vs 기존 최적 전략 비교
    print("\nAdaFed vs Best Previous FL:")
    existing_strategies = [
        "fl_fedavg", "fl_fedprox", "fl_scaffold", "fl_fedmd", "fl_feddf"
    ]
    for model in ALL_MODELS:
        adafed_ade = results[model].get("fl_adafed", None)
        il_ade = results[model].get("il_baseline", None)

        # 기존 5개 전략 중 최적
        best_prev = float("inf")
        best_prev_name = "-"
        for s in existing_strategies:
            ade = results[model].get(s, None)
            if ade is not None and ade < best_prev:
                best_prev = ade
                best_prev_name = s.replace("fl_", "")

        if adafed_ade is not None and best_prev < float("inf"):
            delta = adafed_ade - best_prev
            vs_il = f"(IL: {adafed_ade - il_ade:+.2f})" if il_ade else ""
            improvement = "BETTER" if delta < 0 else "worse"
            print(f"  {model:<14} AdaFed={adafed_ade:.2f}, "
                  f"Prev Best={best_prev:.2f} ({best_prev_name}), "
                  f"Delta={delta:+.2f} [{improvement}] {vs_il}")

    print("=" * 100)


def save_final_comparison(results):
    """최종 비교 CSV 저장."""
    csv_path = os.path.join(PROJECT_ROOT, "results", "final_comparison.csv")

    fieldnames = ["model"] + ALL_STRATEGIES + [
        "best_fl_strategy", "best_fl_ade",
        "adafed_vs_best_prev",
    ]

    existing_strategies = [
        "fl_fedavg", "fl_fedprox", "fl_scaffold", "fl_fedmd", "fl_feddf"
    ]

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for model in ALL_MODELS:
            row = {"model": model}

            for s in ALL_STRATEGIES:
                ade = results[model].get(s, None)
                row[s] = f"{ade:.2f}" if ade is not None else ""

            # Best FL (all strategies including adafed)
            best_ade = float("inf")
            best_name = ""
            for s in ALL_STRATEGIES:
                if s == "il_baseline":
                    continue
                ade = results[model].get(s, None)
                if ade is not None and ade < best_ade:
                    best_ade = ade
                    best_name = s.replace("fl_", "")
            row["best_fl_strategy"] = best_name
            row["best_fl_ade"] = f"{best_ade:.2f}" if best_ade < float("inf") else ""

            # AdaFed vs previous best
            adafed_ade = results[model].get("fl_adafed", None)
            best_prev = float("inf")
            for s in existing_strategies:
                ade = results[model].get(s, None)
                if ade is not None and ade < best_prev:
                    best_prev = ade
            if adafed_ade is not None and best_prev < float("inf"):
                row["adafed_vs_best_prev"] = f"{adafed_ade - best_prev:+.2f}"
            else:
                row["adafed_vs_best_prev"] = ""

            writer.writerow(row)

    log.info("Final comparison saved: %s", csv_path)


def main():
    parser = argparse.ArgumentParser(
        description="Heterogeneous FL - AdaFed Final Experiment"
    )
    parser.add_argument(
        "--skip-training", action="store_true",
        help="Skip AdaFed training, evaluate existing results only",
    )
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--local-epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--data-dir", default="data/driving")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--mu", type=float, default=0.01,
                        help="FedProx mu for bev_lift tier")
    parser.add_argument("--alpha-init", type=float, default=0.5,
                        help="Initial blending alpha")
    # train_fl.py 호환을 위한 추가 인자
    parser.add_argument("--kd-weight", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=1.0)

    args = parser.parse_args()

    # 데이터 경로 해석
    if not os.path.isabs(args.data_dir):
        args.data_dir = os.path.join(PROJECT_ROOT, args.data_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Device: %s", device)

    # ── 1. AdaFed 학습 ──────────────────────────────────────
    if not args.skip_training:
        train_adafed(args, device)
    else:
        log.info("Skipping AdaFed training (--skip-training)")

    # ── 2. 결과 로드 및 비교 ────────────────────────────────
    log.info("Loading results...")
    results = load_results()

    # 결과 출력
    print_comparison(results)

    # CSV 저장
    save_final_comparison(results)

    log.info("Done!")


if __name__ == "__main__":
    main()
