"""Draw the Random Search heatmap used in the E1 slides.

Values are the best-epoch validation accuracy of each trial, copied from
random_search_results.md (run e1-random-search-s42-20261218T092751070131Z).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent / "figures"

# (batch size, optimizer, lr, scheduler, label smoothing, weight decay)
TRIAL_SETTINGS = [
    (8, "AdamW", "3e-4", "Fixed", "0.1", "0"),
    (8, "Adam", "1e-4", "Exp", "0", "0"),
    (16, "Adam", "3e-4", "Exp", "0", "1e-2"),
    (16, "Adam", "1e-4", "Exp", "0.1", "1e-2"),
    (16, "Adam", "1e-4", "Cyc", "0", "0"),
    (8, "AdamW", "3e-4", "Exp", "0.1", "1e-2"),
    (8, "AdamW", "1e-4", "Exp", "0.1", "1e-3"),
    (32, "AdamW", "3e-4", "Cyc", "0.1", "0"),
    (8, "AdamW", "1e-4", "Cyc", "0", "1e-2"),
    (32, "SGD", "1e-2", "Exp", "0", "1e-2"),
]
TRIALS = [
    f"T{i:02d} bs{bs:<3}{opt:<6}{lr:<6}{sch:<6}LS {ls:<4}wd {wd:<4}"
    for i, (bs, opt, lr, sch, ls, wd) in enumerate(TRIAL_SETTINGS, 1)
]
MODELS = ["M1 Custom CNN", "M2 VGG-16", "M3 ResNet-34"]
ACC = np.array([
    [99.11, 95.83, 99.16],
    [98.82, 98.30, 99.11],
    [97.56, 84.68, 96.99],
    [97.18, 91.50, 98.21],
    [99.19, 98.19, 99.26],
    [99.26, 98.24, 99.31],
    [99.05, 99.19, 99.29],
    [99.43, 96.33, 99.49],
    [99.11, 97.58, 99.11],
    [91.32, 83.65, 95.03],
])


def main() -> None:
    OUT.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.6, 5.2), dpi=200)
    im = ax.imshow(ACC, cmap="Blues", vmin=82, vmax=100, aspect="auto")
    best = ACC.argmax(axis=0)
    for i in range(ACC.shape[0]):
        for j in range(ACC.shape[1]):
            v = ACC[i, j]
            color = "white" if v > 95 else "#1f2d3d"
            weight = "bold" if best[j] == i else "normal"
            text = f"{v:.2f}" + (" ★" if best[j] == i else "")
            ax.text(j, i, text, ha="center", va="center", color=color,
                    fontsize=11, fontweight=weight)
    ax.set_xticks(range(len(MODELS)), MODELS, fontsize=11)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(TRIALS)), TRIALS, fontsize=9, family="monospace")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("Validation accuracy (%)")
    fig.tight_layout()
    fig.savefig(OUT / "random_search_heatmap.png", bbox_inches="tight")
    print("wrote", OUT / "random_search_heatmap.png")


if __name__ == "__main__":
    main()
