from pathlib import Path

import pandas as pd

from src.data import build_pair_dataset
from src.modeling import get_feature_columns, split_train_valid_test


def write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def test_build_pair_dataset_from_small_ego_network(tmp_path: Path) -> None:
    write_text(tmp_path / "0.edges", "1 2\n1 3\n2 3\n3 4\n4 5\n")
    write_text(
        tmp_path / "0.feat",
        "1 1 0 1\n2 1 1 0\n3 1 0 0\n4 0 1 1\n5 0 1 0\n",
    )
    write_text(tmp_path / "0.circles", "circle0 1 2 3\ncircle1 4 5\n")

    data, meta = build_pair_dataset(tmp_path, max_pos_per_ego=10, neg_ratio=1.0)

    assert data.shape[0] > 0
    assert data["target"].isin([0, 1]).all()
    assert "jaccard_neighbors" in data.columns
    assert meta.loc[0, "circles_used"] == 2


def test_group_split_keeps_ego_ids_apart() -> None:
    rows = []
    for ego_id in range(8):
        for target in [0, 1, 0, 1]:
            rows.append(
                {
                    "ego_id": str(ego_id),
                    "degree_u": ego_id + 1,
                    "degree_v": ego_id + 2,
                    "common_neighbors": target,
                    "jaccard_neighbors": 0.1,
                    "adamic_adar": 0.2,
                    "preferential_attachment": 5,
                    "clustering_u": 0.3,
                    "clustering_v": 0.4,
                    "feature_overlap": 2,
                    "feature_jaccard": 0.5,
                    "target": target,
                }
            )

    data = pd.DataFrame(rows)
    train, valid, test = split_train_valid_test(data)

    assert set(train["ego_id"]).isdisjoint(valid["ego_id"])
    assert set(train["ego_id"]).isdisjoint(test["ego_id"])
    assert set(valid["ego_id"]).isdisjoint(test["ego_id"])
    assert "target" not in get_feature_columns(data)
