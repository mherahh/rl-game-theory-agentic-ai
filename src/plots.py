import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def smooth(x, w=200):
    return np.convolve(x, np.ones(w) / w, mode="valid")


def curve_with_band(ax, runs, label, w=200):
    arr = np.array([smooth(r, w) for r in runs])
    m, s = arr.mean(0), arr.std(0)
    xs = np.arange(len(m)) + w
    ax.plot(xs, m, label=label)
    ax.fill_between(xs, m - s, m + s, alpha=0.2)


def plot_learning(results, key, ylabel, title, path):
    fig, ax = plt.subplots(figsize=(7, 4))
    for label, runs in results.items():
        curve_with_band(ax, runs[key], label)
    ax.set_xlabel("Training episode"); ax.set_ylabel(ylabel); ax.set_title(title)
    ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_bar(names, values, errs, ylabel, title, path):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(names, values, yerr=errs, capsize=4, color=["#9aa5b1", "#2f6fdb", "#e08a1e"][:len(names)])
    ax.set_ylabel(ylabel); ax.set_title(title); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_test_summary(summary, names, path):
    """Two panels: success rate and average steps on the test episodes."""
    colors = ["#9aa5b1", "#2f6fdb", "#e08a1e"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    succ = [summary[n]["success_rate"][0] * 100 for n in names]
    steps = [summary[n]["avg_steps"][0] for n in names]
    for ax, vals, yl, ti in [(axes[0], succ, "Episodes solved (%)", "Success rate (greedy policy)"),
                             (axes[1], steps, "Average steps per episode", "Episode length (lower is better)")]:
        bars = ax.bar(names, vals, color=colors[:len(names)])
        ax.bar_label(bars, fmt="%.1f", padding=2)
        ax.set_ylabel(yl); ax.set_title(ti); ax.grid(axis="y", alpha=0.3)
        ax.set_ylim(0, max(vals) * 1.15)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
