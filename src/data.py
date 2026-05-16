import itertools
import math
import random
import shutil
import tarfile
import urllib.request
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from src.config import (
    PAIR_DATASET_PATH,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    SNAP_ARCHIVE_PATH,
    SNAP_DATASET_DIR,
    SNAP_FACEBOOK_URL,
)


def ensure_snap_facebook_dataset(
    dataset_dir: Path = SNAP_DATASET_DIR,
    archive_path: Path = SNAP_ARCHIVE_PATH,
    url: str = SNAP_FACEBOOK_URL,
) -> Path:
    if (dataset_dir / "0.edges").exists():
        return dataset_dir

    nested_dir = dataset_dir / "facebook"
    if (nested_dir / "0.edges").exists():
        for file_path in nested_dir.iterdir():
            shutil.move(str(file_path), dataset_dir / file_path.name)
        nested_dir.rmdir()
        return dataset_dir

    dataset_dir.mkdir(parents=True, exist_ok=True)
    archive_path.parent.mkdir(parents=True, exist_ok=True)

    if not archive_path.exists():
        urllib.request.urlretrieve(url, archive_path)

    with tarfile.open(archive_path, "r:gz") as archive:
        for member in archive.getmembers():
            if member.isdir():
                continue
            source = archive.extractfile(member)
            if source is None:
                continue
            target_path = dataset_dir / Path(member.name).name
            target_path.write_bytes(source.read())

    return dataset_dir


def load_ego_overview(dataset_dir: Path) -> pd.DataFrame:
    rows = []
    ego_ids = sorted((path.stem for path in dataset_dir.glob("*.edges")), key=int)

    for ego_id in ego_ids:
        graph = nx.read_edgelist(dataset_dir / f"{ego_id}.edges")
        feat_rows = sum(1 for _ in open(dataset_dir / f"{ego_id}.feat", encoding="utf-8"))
        circle_count = sum(
            1
            for line in open(dataset_dir / f"{ego_id}.circles", encoding="utf-8")
            if len(line.split()) > 2
        )
        rows.append(
            {
                "ego_id": ego_id,
                "graph_nodes": graph.number_of_nodes(),
                "edges": graph.number_of_edges(),
                "rows_with_profile_features": feat_rows,
                "circles": circle_count,
            }
        )

    return pd.DataFrame(rows)


def _load_circles(circle_path: Path, valid_nodes: set[str]) -> list[list[str]]:
    circles = []
    with open(circle_path, encoding="utf-8") as file:
        for line in file:
            parts = line.strip().split()
            if len(parts) <= 2:
                continue
            members = sorted(set(parts[1:]) & valid_nodes)
            if len(members) >= 2:
                circles.append(members)
    return circles


def _build_positive_pairs(
    circles: list[list[str]],
    max_pairs: int,
    seed: int,
) -> tuple[list[tuple[str, str]], set[tuple[str, str]]]:
    positive_pairs = set()
    for circle in circles:
        for user_a, user_b in itertools.combinations(circle, 2):
            positive_pairs.add((user_a, user_b))

    all_positive_pairs = set(positive_pairs)
    pairs = list(positive_pairs)
    if len(pairs) > max_pairs:
        pairs = random.Random(seed).sample(pairs, max_pairs)
    return pairs, all_positive_pairs


def _build_negative_pairs(
    valid_nodes: list[str],
    used_pairs: set[tuple[str, str]],
    target_count: int,
    seed: int,
) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    negative_pairs = []
    attempts = 0
    max_attempts = target_count * 40 + 1000

    while len(negative_pairs) < target_count and attempts < max_attempts:
        user_a, user_b = rng.sample(valid_nodes, 2)
        if user_a > user_b:
            user_a, user_b = user_b, user_a
        pair = (user_a, user_b)
        if pair not in used_pairs:
            negative_pairs.append(pair)
            used_pairs.add(pair)
        attempts += 1

    return negative_pairs


def build_pair_dataset(
    dataset_dir: Path,
    max_pos_per_ego: int = 1500,
    neg_ratio: float = 1.0,
    seed: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    random.seed(seed)
    np.random.seed(seed)

    rows = []
    meta_rows = []
    ego_ids = sorted((path.stem for path in dataset_dir.glob("*.edges")), key=int)

    for ego_id in ego_ids:
        graph = nx.read_edgelist(dataset_dir / f"{ego_id}.edges")
        feat_df = pd.read_csv(dataset_dir / f"{ego_id}.feat", sep=" ", header=None)
        node_ids = feat_df.iloc[:, 0].astype(str).tolist()
        feat_matrix = feat_df.iloc[:, 1:].astype(np.int8).to_numpy()
        feat_map = {node_ids[index]: feat_matrix[index] for index in range(len(node_ids))}

        valid_nodes = sorted(set(node_ids) & set(graph.nodes()))
        valid_node_set = set(valid_nodes)
        if len(valid_nodes) < 2:
            continue

        circles = _load_circles(dataset_dir / f"{ego_id}.circles", valid_node_set)
        positive_pairs, all_positive_pairs = _build_positive_pairs(circles, max_pos_per_ego, seed)
        used_pairs = set(all_positive_pairs)
        negative_pairs = _build_negative_pairs(
            valid_nodes=valid_nodes,
            used_pairs=used_pairs,
            target_count=int(len(positive_pairs) * neg_ratio),
            seed=seed,
        )

        neighbors = {node: set(graph.neighbors(node)) for node in valid_nodes}
        degrees = {node: len(neighbors[node]) for node in valid_nodes}
        clustering = nx.clustering(graph, nodes=valid_nodes)

        def make_row(user_a: str, user_b: str, target: int) -> dict[str, float | int | str]:
            neighbors_a = neighbors[user_a]
            neighbors_b = neighbors[user_b]
            common_nodes = neighbors_a & neighbors_b
            union_nodes = neighbors_a | neighbors_b
            common_neighbors = len(common_nodes)
            adamic_adar = sum(1 / math.log(degrees[node]) for node in common_nodes if degrees[node] > 1)

            features_a = feat_map[user_a]
            features_b = feat_map[user_b]
            feature_overlap = int(np.logical_and(features_a == 1, features_b == 1).sum())
            feature_union = int(np.logical_or(features_a == 1, features_b == 1).sum())

            return {
                "ego_id": ego_id,
                "degree_u": degrees[user_a],
                "degree_v": degrees[user_b],
                "common_neighbors": common_neighbors,
                "jaccard_neighbors": common_neighbors / len(union_nodes) if union_nodes else 0.0,
                "adamic_adar": adamic_adar,
                "preferential_attachment": degrees[user_a] * degrees[user_b],
                "clustering_u": clustering.get(user_a, 0.0),
                "clustering_v": clustering.get(user_b, 0.0),
                "feature_overlap": feature_overlap,
                "feature_jaccard": feature_overlap / feature_union if feature_union else 0.0,
                "target": target,
            }

        for user_a, user_b in positive_pairs:
            rows.append(make_row(user_a, user_b, 1))
        for user_a, user_b in negative_pairs:
            rows.append(make_row(user_a, user_b, 0))

        meta_rows.append(
            {
                "ego_id": ego_id,
                "nodes_used": len(valid_nodes),
                "circles_used": len(circles),
                "positive_pairs_used": len(positive_pairs),
                "negative_pairs_used": len(negative_pairs),
            }
        )

    return pd.DataFrame(rows), pd.DataFrame(meta_rows)


def prepare_pair_dataset(
    force_rebuild: bool = False,
    max_pos_per_ego: int = 1500,
    neg_ratio: float = 1.0,
) -> pd.DataFrame:
    if PAIR_DATASET_PATH.exists() and not force_rebuild:
        return pd.read_csv(PAIR_DATASET_PATH)

    dataset_dir = ensure_snap_facebook_dataset()
    pair_df, _ = build_pair_dataset(
        dataset_dir=dataset_dir,
        max_pos_per_ego=max_pos_per_ego,
        neg_ratio=neg_ratio,
    )

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    pair_df.to_csv(PAIR_DATASET_PATH, index=False)
    return pair_df
