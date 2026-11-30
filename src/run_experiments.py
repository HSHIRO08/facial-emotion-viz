"""
So sánh 3 cấu hình trên CÙNG dữ liệu, CÙNG seed và CÙNG siêu tham số huấn luyện:

    A_baseline           : resize + chuẩn hoá (pipeline gốc)
    B_enhanced           : căn chỉnh khuôn mặt + khử nhiễu + CLAHE
    C_enhanced_geometric : B + nhánh đặc trưng hình học (model lai)

Mỗi cấu hình được train (chọn checkpoint theo val_loss) rồi đánh giá một lần trên tập test.
Kết quả ghi ở checkpoints/experiments/: results.json, results.csv (+ thư mục từng cấu hình).

Chạy: python run_experiments.py [--epochs 12 --patience 4] [--only A_baseline B_enhanced]
Yêu cầu: manifest (build_manifest_template.py) và landmark cache (landmark_cache.py).
"""

import argparse
import json
import os

import pandas as pd

from config import CLASS_LABELS, EARLY_STOPPING_PATIENCE, EXPERIMENT_DIR, NUM_EPOCHS, RANDOM_SEED
from evaluate import evaluate_checkpoint
from train import TrainSettings, train_model

EXPERIMENTS = {
    "A_baseline": {"preprocess_preset": "baseline", "use_geometric_features": False},
    "B_enhanced": {"preprocess_preset": "enhanced", "use_geometric_features": False},
    "C_enhanced_geometric": {"preprocess_preset": "enhanced", "use_geometric_features": True},
}


def run_experiment(name: str, epochs: int, patience: int, seed: int, output_root: str) -> dict:
    spec = EXPERIMENTS[name]
    run_dir = os.path.join(output_root, name)
    checkpoint_path = os.path.join(run_dir, "best_model.pt")
    print(f"\n=== {name}: {spec} ===")
    settings = TrainSettings(epochs=epochs, patience=patience, seed=seed, checkpoint_path=checkpoint_path, **spec)
    summary = train_model(settings)
    metrics = evaluate_checkpoint(checkpoint_path, output_dir=run_dir)
    return {
        "experiment": name,
        **spec,
        "best_epoch": summary["best"]["epoch"],
        "val_loss": summary["best"]["val_loss"],
        "val_macro_f1": summary["best"]["val_macro_f1"],
        "test": metrics,
    }


def write_reports(results: list, output_root: str) -> pd.DataFrame:
    os.makedirs(output_root, exist_ok=True)
    with open(os.path.join(output_root, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    rows = []
    for r in results:
        t = r["test"]
        row = {
            "experiment": r["experiment"],
            "best_epoch": r["best_epoch"],
            "val_macro_f1": round(r["val_macro_f1"], 4),
            "test_accuracy": round(t["accuracy"], 4),
            "test_macro_precision": round(t["macro_precision"], 4),
            "test_macro_recall": round(t["macro_recall"], 4),
            "test_macro_f1": round(t["macro_f1"], 4),
            "test_weighted_f1": round(t["weighted_f1"], 4),
            "forward_ms_per_image": round(t["model_forward_ms_per_image"], 3),
            "preprocess_ms_per_image": round(t["preprocess_ms_per_image"], 3),
        }
        for label in CLASS_LABELS:
            row[f"f1_{label}"] = round(t["per_class"][label]["f1"], 4)
        rows.append(row)

    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(output_root, "results.csv"), index=False)
    print("\n" + table.to_string(index=False))
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--patience", type=int, default=EARLY_STOPPING_PATIENCE)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--only", nargs="+", choices=sorted(EXPERIMENTS), default=sorted(EXPERIMENTS))
    parser.add_argument("--output-dir", default=EXPERIMENT_DIR)
    args = parser.parse_args()

    results = [run_experiment(name, args.epochs, args.patience, args.seed, args.output_dir) for name in args.only]
    write_reports(results, args.output_dir)


if __name__ == "__main__":
    main()
