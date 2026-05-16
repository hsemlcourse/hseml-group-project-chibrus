import argparse

import pandas as pd

from src.config import FEATURE_IMPORTANCE_PATH, METRICS_PATH, PROCESSED_DATA_DIR
from src.data import prepare_pair_dataset
from src.modeling import get_feature_importance, run_experiments, save_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force-rebuild", action="store_true")
    parser.add_argument("--max-pos-per-ego", type=int, default=1500)
    parser.add_argument("--neg-ratio", type=float, default=1.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = prepare_pair_dataset(
        force_rebuild=args.force_rebuild,
        max_pos_per_ego=args.max_pos_per_ego,
        neg_ratio=args.neg_ratio,
    )
    metrics, best_model, feature_columns = run_experiments(data)
    importance = get_feature_importance(best_model, feature_columns)

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    metrics.round(6).to_csv(METRICS_PATH, index=False)
    importance.round(6).to_csv(FEATURE_IMPORTANCE_PATH, index=False)
    save_model(best_model, feature_columns, metrics)

    test_metrics = metrics[metrics["split"] == "test"].copy()
    test_metrics = test_metrics.sort_values(["pr_auc", "f1"], ascending=False)
    print("Dataset shape:", data.shape)
    print(pd.read_csv(METRICS_PATH).to_string(index=False))
    print("Best test row:")
    print(test_metrics.head(1).to_string(index=False))


if __name__ == "__main__":
    main()
