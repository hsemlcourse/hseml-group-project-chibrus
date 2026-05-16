import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import PAIR_DATASET_PATH, PROJECT_ROOT
from src.data import prepare_pair_dataset

FIGURE_DIR = PROJECT_ROOT / "report" / "figures"


def save_figures() -> None:
    matplotlib.use("Agg")
    data = pd.read_csv(PAIR_DATASET_PATH) if PAIR_DATASET_PATH.exists() else prepare_pair_dataset()

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    target_counts = data["target"].value_counts().sort_index()
    plt.figure(figsize=(6, 4))
    sns.barplot(x=target_counts.index.astype(str), y=target_counts.values)
    plt.xlabel("target")
    plt.ylabel("rows")
    plt.title("Target balance")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "target_balance.png", dpi=160)
    plt.close()

    plot_features = ["common_neighbors", "jaccard_neighbors", "adamic_adar", "feature_overlap"]
    melted = data.melt(id_vars="target", value_vars=plot_features, var_name="feature", value_name="value")
    plt.figure(figsize=(9, 5))
    sns.boxplot(data=melted, x="feature", y="value", hue="target", showfliers=False)
    plt.xlabel("")
    plt.ylabel("value")
    plt.title("Feature values by target")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "feature_by_target.png", dpi=160)
    plt.close()

    corr = data.drop(columns=["ego_id"]).corr(numeric_only=True)
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr, cmap="vlag", center=0, square=True, linewidths=0.3)
    plt.title("Feature correlation")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "correlation_heatmap.png", dpi=160)
    plt.close()


if __name__ == "__main__":
    save_figures()
