"""Read exported PCN CSV files and save training/validation curves as PNGs."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def save_figure(fig, output):
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(output.resolve())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts_dir", type=Path, required=True)
    args = parser.parse_args()
    output_dir = args.artifacts_dir / "curves"
    output_dir.mkdir(exist_ok=True)

    history = sorted(read_csv(args.artifacts_dir / "training_history.csv"),
                     key=lambda row: int(row["epoch"]))
    epochs = [int(row["epoch"]) for row in history]
    fig, ax = plt.subplots(figsize=(9, 5))
    for field, label in (("coarse_loss_raw", "Coarse"),
                         ("fine_loss_raw", "Fine"),
                         ("total_loss_raw", "Total")):
        ax.plot(epochs, [float(row[field]) for row in history], label=label)
    ax.set(xlabel="Epoch (zero-based)", ylabel="Loss (raw)",
           title="PCN training loss")
    ax.grid(alpha=0.25)
    ax.legend()
    save_figure(fig, output_dir / "training_loss.png")

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.step(epochs, [float(row["learning_rate"]) for row in history], where="post")
    ax.set(xlabel="Epoch (zero-based)", ylabel="Learning rate",
           title="Learning rate at epoch start")
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    ax.grid(alpha=0.25)
    save_figure(fig, output_dir / "learning_rate.png")

    validation = []
    for path in (args.artifacts_dir / "val").glob("epoch_*/metric_summary.csv"):
        validation.extend(row for row in read_csv(path)
                          if row["aggregation"] == "category_mean")
    validation.sort(key=lambda row: int(row["epoch"]))
    if validation:
        val_epochs = [int(row["epoch"]) for row in validation]
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        for ax, field, label in zip(axes,
                                   ("cd_l1_raw", "cd_l2_raw", "fscore"),
                                   ("CD-L1 (raw)", "CD-L2 (raw)", "F-score@0.01")):
            ax.plot(val_epochs, [float(row[field]) for row in validation])
            ax.set(xlabel="Epoch (zero-based)", ylabel=label, title=label)
            ax.grid(alpha=0.25)
        fig.suptitle("Validation metrics (mean over categories)")
        save_figure(fig, output_dir / "validation_metrics.png")


if __name__ == "__main__":
    main()
