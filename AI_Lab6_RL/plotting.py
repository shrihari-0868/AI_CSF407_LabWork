"""Plot helpers: moving-average training curves and grid trajectories."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from warehouse_env import N, OBSTACLES


def moving_average(x, window):
    x = np.asarray(x, dtype=float)
    if len(x) < window:
        return np.arange(len(x)), x
    k = np.ones(window) / window
    return np.arange(window - 1, len(x)), np.convolve(x, k, mode="valid")


def training_curves(log, title, path, window=50, x_label="episode"):
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    xr, yr = moving_average(log["returns"], window)
    axes[0].plot(log["returns"], color="0.8", lw=0.6, label="per episode")
    axes[0].plot(xr, yr, color="C0", label=f"moving avg ({window})")
    axes[0].set(title="Training return", xlabel=x_label, ylabel="return")
    axes[0].legend(fontsize=8)
    xs, ys = moving_average(log["success"], window)
    axes[1].plot(xs, ys, color="C2")
    if "collision" in log and any(log["collision"]):
        xc, yc = moving_average(log["collision"], window)
        axes[1].plot(xc, yc, color="C3", label="collision")
        axes[1].legend(["success", "collision"], fontsize=8)
    axes[1].set(title=f"Success rate (moving avg {window})", xlabel=x_label, ylim=(-0.05, 1.05))
    axes[2].plot(log["epsilon"], color="C1")
    axes[2].set(title="epsilon at episode", xlabel=x_label, ylim=(0, 1.05))
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _draw_grid(ax):
    for r in range(N):
        for c in range(N):
            ax.add_patch(plt.Rectangle((c - .5, r - .5), 1, 1, fill=(r, c) in OBSTACLES,
                                       color="0.35" if (r, c) in OBSTACLES else "white", ec="0.6"))
    ax.set_xlim(-.5, N - .5)
    ax.set_ylim(N - .5, -.5)                       # rows increase downwards
    ax.set_xticks(range(N))
    ax.set_yticks(range(N))
    ax.set_xlabel("column")
    ax.set_ylabel("row")
    ax.set_aspect("equal")


def grid_trajectory(paths, labels, title, path, goals=None):
    """paths: list of [(r, c), ...]. Each point is labelled with its time step."""
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    _draw_grid(ax)
    colors = ["C0", "C3", "C2"]
    offsets = [(-0.13, -0.13), (0.13, 0.13), (0, 0)]
    for k, (p, lab) in enumerate(zip(paths, labels)):
        dx, dy = offsets[k]
        ys = [q[0] + dy for q in p]
        xs = [q[1] + dx for q in p]
        ax.plot(xs, ys, "-o", color=colors[k], label=lab, ms=5, alpha=.85)
        for t, (x, y) in enumerate(zip(xs, ys)):
            ax.annotate(str(t), (x, y), textcoords="offset points", xytext=(4, 4),
                        fontsize=7, color=colors[k])
        ax.text(p[0][1] + dx, p[0][0] + dy - .3, "start", color=colors[k], fontsize=7, ha="center")
    if goals:
        for k, gl in enumerate(goals):
            ax.text(gl[1], gl[0] + .35, f"goal {labels[k]}", color=colors[k], fontsize=7, ha="center")
    ax.legend(loc="lower left", fontsize=8)
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def joint_trajectory_frames(path, title, out_path):
    """Small multiples: one panel per joint time step, so simultaneity is explicit."""
    T = len(path)
    cols = min(T, 6)
    rows = int(np.ceil(T / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.3 * cols, 2.4 * rows))
    axes = np.atleast_1d(axes).ravel()
    for t in range(len(axes)):
        ax = axes[t]
        if t >= T:
            ax.axis("off")
            continue
        _draw_grid(ax)
        ax.set_xlabel("")
        ax.set_ylabel("")
        (ra, ca), (rb, cb) = path[t]
        ax.text(ca, ra, "A", ha="center", va="center", color="white", fontsize=11,
                bbox=dict(boxstyle="circle", fc="C0"))
        ax.text(cb, rb, "B", ha="center", va="center", color="white", fontsize=11,
                bbox=dict(boxstyle="circle", fc="C3"))
        ax.set_title(f"t = {t}", fontsize=9)
        ax.tick_params(labelsize=6)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
