# Plots validation and test macro-F1 of every training run (4 models x 3 seeds),
# so the seed-to-seed spread can be compared with the gaps between models.
#
# Run from the project root, after evaluate.py:
#   python -m src.evaluation.plot_runs
#
# Output: results/figures/test_runs.png

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

results_dir = Path("results")
models = ["densenet121", "efficientnet_v2_s", "resnet50", "convnext_tiny"]   # by mean test F1
model_names = {"densenet121": "DenseNet121", "convnext_tiny": "ConvNeXt-Tiny",
               "resnet50": "ResNet50", "efficientnet_v2_s": "EfficientNetV2-S"}
seed_markers = {42: "o", 43: "s", 44: "^"}


if __name__ == "__main__":
    runs = pd.read_csv(results_dir / "test_runs.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, column, title in [(axes[0], "val_f1", "Validation macro-F1"),
                              (axes[1], "test_f1", "Test macro-F1")]:
        for i, model in enumerate(models):
            part = runs[runs["model"] == model]
            for _, row in part.iterrows():
                ax.scatter(row[column], i, marker=seed_markers[row["seed"]], s=70,
                           color="tab:blue", edgecolor="black", linewidth=0.5,
                           label=f"seed {row['seed']}" if i == 0 else None)
            ax.plot(part[column].mean(), i, "|", color="black", markersize=22, markeredgewidth=2,
                    label="mean of 3 seeds" if i == 0 else None)
        ax.set_title(title)
        ax.set_xlim(0.988, 1.0)
        ax.grid(axis="x", alpha=0.3)

    axes[0].set_yticks(range(len(models)))
    axes[0].set_yticklabels([model_names[m] for m in models])
    axes[0].invert_yaxis()
    axes[1].legend(loc="upper right", fontsize=9)
    fig.tight_layout()

    out = results_dir / "figures" / "test_runs.png"
    fig.savefig(out, dpi=130)
    print(f"Saved {out}")
