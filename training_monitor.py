"""
Training monitor: JSON logging + matplotlib live comparison plots.

Usage:
    from training_monitor import TrainingLogger, plot_comparison

    # During training:
    logger = TrainingLogger("experiments/run_name")
    logger.log_epoch(epoch, train_loss=0.5, train_acc=85.0, test_acc=90.0)
    logger.log_robustness(epoch, angles=[0, 1.57], accuracies=[90.0, 85.0])
    logger.save_config({"activation": "cardioid", "lr": 0.001})

    # After training:
    plot_comparison("experiments/", output="comparison.png")
"""

import json
import os
import time
import glob
import numpy as np
from pathlib import Path


class TrainingLogger:
    """Writes training metrics to JSON-lines files for easy comparison."""

    def __init__(self, run_dir, name=None):
        os.makedirs(run_dir, exist_ok=True)
        self.run_dir = run_dir
        self.name = name or os.path.basename(run_dir)
        self.metrics_path = os.path.join(run_dir, "metrics.jsonl")
        self.config_path = os.path.join(run_dir, "config.json")
        self.start_time = time.time()
        self._epoch_data = []

    def save_config(self, config):
        config["_logger_name"] = self.name
        config["_start_time"] = self.start_time
        with open(self.config_path, "w") as f:
            json.dump(config, f, indent=2)

    def log_epoch(self, epoch, **metrics):
        entry = {"epoch": epoch, "wall_time": time.time() - self.start_time}
        entry.update(metrics)
        self._epoch_data.append(entry)
        with open(self.metrics_path, "a") as f:
            f.write(json.dumps(entry) + "\n")

    def log_robustness(self, epoch, angles, accuracies):
        entry = {
            "epoch": epoch,
            "type": "robustness",
            "angles": [float(a) for a in angles],
            "accuracies": [float(a) for a in accuracies],
            "avg_robustness": float(np.mean(accuracies)),
            "min_robustness": float(np.min(accuracies)),
        }
        with open(os.path.join(self.run_dir, "robustness.jsonl"), "a") as f:
            f.write(json.dumps(entry) + "\n")

    def finalize(self, **final_metrics):
        summary = {
            "name": self.name,
            "total_time": time.time() - self.start_time,
            "total_epochs": len(self._epoch_data),
        }
        summary.update(final_metrics)
        with open(os.path.join(self.run_dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)


def load_run(run_dir):
    """Load metrics from a single run directory."""
    metrics_path = os.path.join(run_dir, "metrics.jsonl")
    config_path = os.path.join(run_dir, "config.json")

    config = {}
    if os.path.exists(config_path):
        with open(config_path) as f:
            config = json.load(f)

    epochs = []
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    epochs.append(json.loads(line))

    name = config.get("_logger_name", config.get("activation", os.path.basename(run_dir)))
    return {"name": name, "config": config, "epochs": epochs, "dir": run_dir}


def load_all_runs(base_dir, pattern="*"):
    """Load all runs matching a pattern under base_dir."""
    runs = []
    for d in sorted(glob.glob(os.path.join(base_dir, pattern))):
        if os.path.isdir(d):
            metrics_file = os.path.join(d, "metrics.jsonl")
            config_file = os.path.join(d, "config.json")
            final_file = os.path.join(d, "final_results.json")
            if os.path.exists(metrics_file) or os.path.exists(final_file):
                runs.append(load_run(d))
    return runs


def load_legacy_run(run_dir):
    """Load from the existing final_results.json + config.json format."""
    config_path = os.path.join(run_dir, "config.json")
    results_path = os.path.join(run_dir, "final_results.json")

    config, results = {}, {}
    if os.path.exists(config_path):
        with open(config_path) as f:
            config = json.load(f)
    if os.path.exists(results_path):
        with open(results_path) as f:
            results = json.load(f)

    name = config.get("activation", os.path.basename(run_dir))
    model_type = config.get("model_type", "complex")
    return {
        "name": f"{name} ({model_type})",
        "config": config,
        "results": results,
        "dir": run_dir,
    }


def plot_comparison(base_dir, output=None, title="Activation Function Comparison"):
    """Generate matplotlib comparison plots from all runs in base_dir."""
    import matplotlib.pyplot as plt

    runs = load_all_runs(base_dir)
    if not runs:
        print(f"No runs found in {base_dir}")
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    colors = [
        "#257de0", "#f47230", "#00b894", "#f2a600",
        "#ee7fac", "#008a17", "#6a4ce2", "#ec4647",
    ]

    # --- Loss curves ---
    ax = axes[0, 0]
    for i, run in enumerate(runs):
        if run["epochs"]:
            ep = [e["epoch"] for e in run["epochs"]]
            loss = [e.get("train_loss", e.get("loss")) for e in run["epochs"]]
            if loss[0] is not None:
                ax.plot(ep, loss, color=colors[i % len(colors)], label=run["name"], linewidth=1.5)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training Loss")
    ax.set_title("Training Loss")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.2)

    # --- Test accuracy ---
    ax = axes[0, 1]
    for i, run in enumerate(runs):
        if run["epochs"]:
            ep = [e["epoch"] for e in run["epochs"]]
            acc = [e.get("test_acc", e.get("test_accuracy")) for e in run["epochs"]]
            if acc[0] is not None:
                ax.plot(ep, acc, color=colors[i % len(colors)], label=run["name"], linewidth=1.5)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("Test Accuracy")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.2)

    # --- Wall-clock time ---
    ax = axes[1, 0]
    for i, run in enumerate(runs):
        if run["epochs"]:
            wt = [e.get("wall_time", e["epoch"]) for e in run["epochs"]]
            acc = [e.get("test_acc", e.get("test_accuracy")) for e in run["epochs"]]
            if acc[0] is not None:
                ax.plot(wt, acc, color=colors[i % len(colors)], label=run["name"], linewidth=1.5)
    ax.set_xlabel("Wall Time (s)")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("Accuracy vs Wall Time")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.2)

    # --- Bar chart: best accuracy per run ---
    ax = axes[1, 1]
    names, bests = [], []
    for run in runs:
        if run["epochs"]:
            accs = [e.get("test_acc", e.get("test_accuracy", 0)) for e in run["epochs"]]
            accs = [a for a in accs if a is not None]
            if accs:
                names.append(run["name"])
                bests.append(max(accs))
    if names:
        bars = ax.barh(range(len(names)), bests, color=[colors[i % len(colors)] for i in range(len(names))])
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=8)
        ax.set_xlabel("Best Test Accuracy (%)")
        ax.set_title("Best Accuracy")
        ax.grid(True, alpha=0.2, axis="x")
        for bar, val in zip(bars, bests):
            ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                    f"{val:.1f}%", va="center", fontsize=8)

    plt.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()

    if output:
        plt.savefig(output, dpi=150, bbox_inches="tight")
        print(f"Saved comparison plot to {output}")
    plt.show()
    return fig
