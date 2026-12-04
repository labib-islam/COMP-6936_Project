# Draws the figures used in the presentation slides, in the slides' style
# (light background, large fonts, no titles: the slide gives the text).
# It only reads existing results; nothing is recomputed.
#
# Run from the project root:
#   python -m src.presentation.make_slide_figures
#
# Output in results/figures/slides/:
#   sample_<class>.png        one example image per class, with the expert mask (dataset slide)
#   rq2_pointing.png          pointing game per model, Grad-CAM vs IG, with chance lines
#   xai_dense_examples.png    DenseNet121 Grad-CAM and IG for one glioma, meningioma, pituitary
#   rq3_breakdown.png         pointing game by tumor class and tumor size
#   xai_errors.png            two DenseNet121 errors, maps for the predicted and the true class
#   rq4_scatter.png           test F1 vs Grad-CAM pointing game, 12 runs
#
# The confusion matrix on the slides is results/figures/test_confusion_matrix.png (from evaluate.py).

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src.preprocessing.transforms import letterbox
from src.xai.masks import load_mask, mask_path, valid_region

results_dir = Path("results")
xai_dir = results_dir / "xai"
out_dir = results_dir / "figures" / "slides"

# DenseNet121 representative seed (the selected model)
dense_run = xai_dir / "densenet121_lr0.0001_seed42"

models = ["densenet121", "convnext_tiny", "resnet50", "efficientnet_v2_s"]
model_names = {"densenet121": "DenseNet121", "convnext_tiny": "ConvNeXt-Tiny",
               "resnet50": "ResNet50", "efficientnet_v2_s": "EfficientNetV2-S"}

# images shown on the slides
sample_images = {"glioma": "brisc2025_test_00102_gl_co_t1.jpg",
                 "meningioma": "brisc2025_test_00351_me_ax_t1.jpg",
                 "pituitary": "brisc2025_test_00881_pi_co_t1.jpg"}
error_images = ["brisc2025_test_00281_me_ax_t1.jpg",   # meningioma predicted as no tumor
                "brisc2025_test_00229_gl_sa_t1.jpg"]   # glioma predicted as meningioma

# colours and fonts matching the slides
background = "#FBFAF7"
ink = "#14202E"
soft_ink = "#4A5563"
blue = "#2F6DB5"
orange = "#D9822B"
plt.rcParams.update({"font.size": 15, "axes.edgecolor": "#C9CDD2", "axes.labelcolor": ink,
                     "xtick.color": ink, "ytick.color": ink, "text.color": ink,
                     "axes.spines.top": False, "axes.spines.right": False})

splits = pd.read_csv("data/splits.csv").set_index("path")


# ---------- helpers ----------

def find_path(file_name):
    return [p for p in splits.index if p.endswith(file_name)][0]


def load_view(path):
    # letterboxed image, letterboxed mask, and the region that is not padding
    width, height = splits.loc[path, ["width", "height"]]
    with Image.open(path) as img:
        image = np.array(letterbox(img))
    return image, load_mask(mask_path(path)), valid_region(width, height)


def load_map(run_dir, path, key):
    # key is e.g. "gradcam_pred", "gradcam_true" or "ig_smooth_pred"
    kind = "gradcam" if key.startswith("gradcam") else "ig"
    return np.load(run_dir / "maps" / f"{Path(path).stem}_{kind}.npz")[key].astype(np.float32)


def show_heatmap(ax, path, heatmap, is_ig=False):
    image, mask, region = load_view(path)
    if is_ig:
        heatmap = np.clip(heatmap / (np.percentile(heatmap, 99.5) + 1e-8), 0, 1)   # display only
    peak = np.unravel_index(np.argmax(np.where(region, heatmap, -np.inf)), heatmap.shape)
    ax.imshow(image)
    ax.imshow(heatmap, cmap="jet", alpha=0.45, vmin=0, vmax=1)
    ax.contour(mask, levels=[0.5], colors="white", linewidths=1.6)
    ax.plot(peak[1], peak[0], "w+", markersize=16, markeredgewidth=3)
    ax.axis("off")


def save(fig, name):
    fig.savefig(out_dir / name, dpi=200, facecolor=background, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


# ---------- figures ----------

def figure_samples():
    # one image per class; the no-tumor image is the 4th axial 512x512 test image
    no_tumor = [p for p in splits.index if "_no_" in p and splits.loc[p, "split"] == "test"
                and splits.loc[p, "width"] == 512 and splits.loc[p, "plane"] == "ax"][3]
    paths = {label: find_path(name) for label, name in sample_images.items()}
    paths["no_tumor"] = no_tumor

    for label, path in paths.items():
        with Image.open(path) as img:
            image = np.array(letterbox(img))
        fig, ax = plt.subplots(figsize=(3.6, 3.6))
        ax.imshow(image)
        if label != "no_tumor":
            ax.contour(load_mask(mask_path(path)), levels=[0.5], colors="#FF5A4E", linewidths=2)
        ax.axis("off")
        save(fig, f"sample_{label}.png")


def figure_rq2():
    rq2 = pd.read_csv(results_dir / "xai_rq2.csv")
    fig, ax = plt.subplots(figsize=(10, 5.6), facecolor=background)
    ax.set_facecolor(background)
    x = np.arange(len(models))

    for k, (method, color, label) in enumerate([("gradcam", blue, "Grad-CAM"),
                                                ("ig_smooth", orange, "Integrated Gradients")]):
        values = rq2[rq2["method"] == method].set_index("model").loc[models, "pointing"].values
        bars = ax.bar(x + (k - 0.5) * 0.38, values, 0.36, color=color, label=label)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{value:.2f}",
                    ha="center", fontsize=15, color=ink)

    chance = rq2[rq2["model"] == "chance"].set_index("method")["pointing"]
    ax.axhline(chance["prior"], color=ink, linestyle="--", linewidth=1.5,
               label=f"chance: average-mask prior ({chance['prior']:.2f})")
    ax.axhline(chance["uniform"], color=soft_ink, linestyle=":", linewidth=1.8,
               label=f"chance: uniform map ({chance['uniform']:.2f})")

    ax.set_xticks(x)
    ax.set_xticklabels([model_names[m] for m in models])
    ax.set_ylim(0, 1.18)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("pointing game (hit rate)")
    ax.legend(frameon=False, loc="upper left", fontsize=13, ncol=2)
    save(fig, "rq2_pointing.png")


def figure_dense_examples():
    # row 1: Grad-CAM, row 2: IG (smoothed); one column per tumor class
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 7))
    for c, name in enumerate(sample_images.values()):
        path = find_path(name)
        show_heatmap(axes[0, c], path, load_map(dense_run, path, "gradcam_pred"))
        show_heatmap(axes[1, c], path, load_map(dense_run, path, "ig_smooth_pred"), is_ig=True)
    fig.subplots_adjust(wspace=0.04, hspace=0.04)
    save(fig, "xai_dense_examples.png")


def figure_rq3():
    # bars: mean over the 4 models; whiskers: lowest and highest model
    rq3 = pd.read_csv(results_dir / "xai_rq3.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), facecolor=background, sharey=True)
    panels = [(axes[0], "class", ["meningioma", "pituitary", "glioma"], "by tumor class"),
              (axes[1], "size", ["large", "medium", "small"], "by tumor size (tertiles)")]

    for ax, factor, levels, title in panels:
        ax.set_facecolor(background)
        x = np.arange(len(levels))
        for k, (method, color, label) in enumerate([("gradcam", blue, "Grad-CAM"), ("ig_smooth", orange, "IG")]):
            part = rq3[(rq3["factor"] == factor) & (rq3["method"] == method)]
            by_level = part.groupby("level")["pointing"]
            mean = by_level.mean().loc[levels].values
            low = by_level.min().loc[levels].values
            high = by_level.max().loc[levels].values
            ax.bar(x + (k - 0.5) * 0.38, mean, 0.36, color=color, label=label,
                   yerr=np.vstack([mean - low, high - mean]), capsize=4, ecolor="#5B6470")
        ax.set_xticks(x)
        ax.set_xticklabels(levels)
        ax.set_ylim(0, 1)
        ax.set_title(title, fontsize=16)

    axes[0].set_ylabel("pointing game (mean of 4 models)")
    axes[0].legend(frameon=False, fontsize=14)
    save(fig, "rq3_breakdown.png")


def figure_errors():
    # columns: image with mask, Grad-CAM for the predicted class, Grad-CAM for the true class,
    # IG for the predicted class
    fig, axes = plt.subplots(len(error_images), 4, figsize=(14, 7))
    for r, name in enumerate(error_images):
        path = find_path(name)
        image, mask, _ = load_view(path)
        axes[r, 0].imshow(image)
        axes[r, 0].contour(mask, levels=[0.5], colors="#FF5A4E", linewidths=2)
        axes[r, 0].axis("off")
        show_heatmap(axes[r, 1], path, load_map(dense_run, path, "gradcam_pred"))
        show_heatmap(axes[r, 2], path, load_map(dense_run, path, "gradcam_true"))
        show_heatmap(axes[r, 3], path, load_map(dense_run, path, "ig_smooth_pred"), is_ig=True)
    fig.subplots_adjust(wspace=0.04, hspace=0.04)
    save(fig, "xai_errors.png")


def figure_rq4():
    rq4 = pd.read_csv(results_dir / "xai_rq4.csv")
    colors = {"densenet121": "#2F6DB5", "convnext_tiny": "#D9822B",
              "resnet50": "#2E8B6E", "efficientnet_v2_s": "#8A5DB5"}
    markers = {"densenet121": "o", "convnext_tiny": "s", "resnet50": "^", "efficientnet_v2_s": "D"}

    fig, ax = plt.subplots(figsize=(10, 5.8), facecolor=background)
    ax.set_facecolor(background)
    for model in models:
        part = rq4[rq4["model"] == model]
        ax.scatter(part["test_f1"], part["pointing"], s=140, color=colors[model], marker=markers[model],
                   label=model_names[model], edgecolor=ink, linewidth=0.6)
    ax.set_xlabel("test macro-F1")
    ax.set_ylabel("Grad-CAM pointing game")
    ax.set_ylim(0, 0.6)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=13, loc="lower left")
    save(fig, "rq4_scatter.png")


if __name__ == "__main__":
    out_dir.mkdir(parents=True, exist_ok=True)
    figure_samples()
    figure_rq2()
    figure_dense_examples()
    figure_rq3()
    figure_errors()
    figure_rq4()
    print(f"Saved slide figures to {out_dir}")
