# Two figures for the report. Only existing results are read; nothing is recomputed.
#
#   results/figures/dataset_samples.png   one test image per class, tumor mask outlined in red
#   results/figures/xai_two_examples.png  DenseNet121 (seed 42): two test images with Grad-CAM and IG
#
# In the heatmap panels: white outline = tumor mask, white + = hottest pixel (the pointing-game point).
#
# Run from the project root:
#   uv run python -m src.report.make_report_figures

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.preprocessing.transforms import letterbox
from src.xai.masks import load_mask, mask_path
from src.xai.xai_figures import load_map, load_scores, load_splits, load_view, score_of, score_title

fig_dir = Path("results/figures")
dense_run = Path("results/xai/densenet121_lr0.0001_seed42")   # selected model, representative seed

# same example images as the presentation's dataset slide
sample_images = {"glioma": "brisc2025_test_00102_gl_co_t1.jpg",
                 "meningioma": "brisc2025_test_00351_me_ax_t1.jpg",
                 "pituitary": "brisc2025_test_00881_pi_co_t1.jpg",
                 "no tumor": "brisc2025_test_00593_no_ax_t1.jpg"}

# both correctly classified; see the report text for why these two were chosen
xai_images = [("large tumor", "brisc2025_test_00387_me_ax_t1.jpg"),   # both methods hit
              ("small tumor", "brisc2025_test_00362_me_ax_t1.jpg")]   # Grad-CAM misses, IG hits

plane_names = {"ax": "axial", "co": "coronal", "sa": "sagittal"}
method_names = {"gradcam": "Grad-CAM", "ig_smooth": "Integrated Gradients"}


def find_path(file_name):
    return [p for p in load_splits().index if p.endswith(file_name)][0]


def figure_dataset():
    fig, axes = plt.subplots(1, len(sample_images), figsize=(12, 3.4))
    for ax, (label, name) in zip(axes, sample_images.items()):
        path = find_path(name)
        with Image.open(path) as img:
            ax.imshow(np.array(letterbox(img)))
        if label != "no tumor":
            ax.contour(load_mask(mask_path(path)), levels=[0.5], colors="red", linewidths=1.2)
        plane = plane_names[load_splits().loc[path, "plane"]]
        ax.set_title(f"{label.capitalize()} ({plane})", fontsize=12)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(fig_dir / "dataset_samples.png", dpi=150)
    plt.close(fig)


def show_heatmap(ax, path, heatmap, method, title):
    image, mask, region = load_view(path)
    # the + is taken from the map itself, before the display scaling below
    peak = np.unravel_index(np.argmax(np.where(region, heatmap, -np.inf)), heatmap.shape)
    if method != "gradcam":
        heatmap = np.clip(heatmap / (np.percentile(heatmap, 99.5) + 1e-8), 0, 1)   # display only

    ax.imshow(image)
    ax.imshow(heatmap, cmap="jet", alpha=0.45, vmin=0, vmax=1)
    ax.contour(mask, levels=[0.5], colors="white", linewidths=1)
    ax.plot(peak[1], peak[0], "w+", markersize=14, markeredgewidth=2.5)
    ax.set_title(title, fontsize=11)
    ax.axis("off")


def figure_xai():
    scores = load_scores(dense_run)
    fig, axes = plt.subplots(len(xai_images), 3, figsize=(10, 3.9 * len(xai_images)))
    for r, (kind, name) in enumerate(xai_images):
        path = find_path(name)
        image, mask, _ = load_view(path)
        share = score_of(scores, path, "gradcam")["tumor_share"]
        axes[r, 0].imshow(image)
        axes[r, 0].contour(mask, levels=[0.5], colors="red", linewidths=1.2)
        axes[r, 0].set_title(f"{load_splits().loc[path, 'label'].capitalize()}, {kind}\n"
                             f"({share:.1%} of the image)", fontsize=11)
        axes[r, 0].axis("off")
        for c, method in enumerate(method_names, start=1):
            title = score_title(method_names[method], score_of(scores, path, method))
            show_heatmap(axes[r, c], path, load_map(dense_run, path, method), method, title)
    fig.tight_layout()
    fig.savefig(fig_dir / "xai_two_examples.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    figure_dataset()
    figure_xai()
    print(f"Saved dataset_samples.png and xai_two_examples.png to {fig_dir}")
