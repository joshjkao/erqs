"""Utilities for indexing and plotting ERQS parameter-sweep outputs.

Paths in a manifest are interpreted relative to ``base_dir`` when supplied.
Use :func:`load_and_index_trials` to resolve them relative to the manifest.
"""

from pathlib import Path

import numpy as np
import pandas as pd


FINAL_METRICS = ("energy", "memory", "free_energy")


def _output_path(value, base_dir):
    path = Path(value)
    if not path.is_absolute() and base_dir is not None:
        path = Path(base_dir) / path
    return path


def summarize_trials(instances, base_dir=None):
    """Annotate manifest rows and collect each available output's final metrics.

    Parameters
    ----------
    instances : pandas.DataFrame
        Manifest containing ``out_file``, ``n_updates``, ``h_stem``,
        ``lambda``, ``start_temp``, and ``end_temp`` columns.
    base_dir : path-like, optional
        Directory used to resolve relative ``out_file`` paths.

    Returns
    -------
    tuple[pandas.DataFrame, pandas.DataFrame]
        A copy of the manifest with ``exists`` and ``is_complete`` columns,
        and one row per non-empty output containing its final metrics and
        identifying parameters. Existing empty output files are marked as
        existing but incomplete and are omitted from the final-metrics table.
    """
    required = {
        "out_file", "n_updates", "h_stem", "lambda", "start_temp", "end_temp"
    }
    missing = required.difference(instances.columns)
    if missing:
        raise ValueError(f"instances is missing required columns: {sorted(missing)}")

    annotated = instances.copy()
    exists_flags = []
    complete_flags = []
    final_states = []

    for _, row in annotated.iterrows():
        out_path = _output_path(row["out_file"], base_dir)
        exists = out_path.is_file()
        exists_flags.append(exists)
        if not exists:
            complete_flags.append(False)
            continue

        output = pd.read_csv(out_path)
        if output.empty:
            complete_flags.append(False)
            continue
        missing_metrics = set(FINAL_METRICS).difference(output.columns)
        if missing_metrics:
            raise ValueError(
                f"{out_path} is missing required metric columns: "
                f"{sorted(missing_metrics)}"
            )

        complete = len(output) == row["n_updates"]
        complete_flags.append(complete)
        final_states.append(
            {
                "h_stem": row["h_stem"],
                "lambda": row["lambda"],
                "energy": output["energy"].iloc[-1],
                "memory": output["memory"].iloc[-1],
                "start_temp": row["start_temp"],
                "end_temp": row["end_temp"],
                "free_energy": output["free_energy"].iloc[-1],
                "is_complete": complete,
            }
        )

    annotated["exists"] = exists_flags
    annotated["is_complete"] = complete_flags
    return annotated, pd.DataFrame(final_states)


def load_and_index_trials(manifest_path):
    """Load a CSV manifest and index output files relative to its directory."""
    manifest_path = Path(manifest_path)
    instances = pd.read_csv(manifest_path)
    return summarize_trials(instances, base_dir=manifest_path.parent)


def plot_energy_memory(final_states, show_incomplete=False, ax=None):
    """Plot final physical energy against memory, grouped by lambda."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots()

    if final_states.empty:
        raise ValueError("final_states contains no output rows to plot")
    required = {"lambda", "memory", "energy", "is_complete"}
    missing = required.difference(final_states.columns)
    if missing:
        raise ValueError(f"final_states is missing required columns: {sorted(missing)}")

    lambdas = np.unique(final_states["lambda"])
    sizes = np.linspace(50, 10, len(lambdas))
    for lam, size in zip(lambdas, sizes):
        selected = final_states[
            (final_states["lambda"] == lam)
            & (final_states["is_complete"] | show_incomplete)
        ]
        ax.scatter(selected["memory"], selected["energy"], s=size, label=f"$\\lambda={lam}$")

    ax.set_title("physical energy vs memory")
    ax.set_xlabel("memory (number of nodes)")
    ax.set_ylabel("physical energy")
    ax.legend()
    return ax


def plot_timeseries_metrics(
    instances,
    metrics=("energy", "memory", "free_energy"),
    title=None,
    axes=None,
    base_dir=None,
):
    """Plot mean metric trajectories with standard-deviation error bands.

    Relative output paths are resolved against ``base_dir`` when provided.
    Missing output files are skipped. Returns the Matplotlib axes as a list.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    metrics = tuple(metrics)
    if not metrics:
        raise ValueError("metrics must contain at least one column")
    required = {"out_file", "lambda"}
    missing = required.difference(instances.columns)
    if missing:
        raise ValueError(f"instances is missing required columns: {sorted(missing)}")

    frames = []
    for _, row in instances.iterrows():
        out_path = _output_path(row["out_file"], base_dir)
        if not out_path.is_file():
            continue
        frame = pd.read_csv(out_path, usecols=list(metrics))
        if frame.empty:
            continue
        frame["step"] = frame.index
        frame["lambda"] = row["lambda"]
        frames.append(frame)

    if not frames:
        raise ValueError("No valid output files found in `instances`.")
    combined = pd.concat(frames, ignore_index=True)

    if axes is None:
        fig, axes = plt.subplots(
            1,
            len(metrics),
            figsize=(5 * len(metrics), 4),
            sharex=True,
            constrained_layout=True,
        )
        if len(metrics) == 1:
            axes = [axes]
        else:
            axes = list(axes)
    else:
        axes = list(np.atleast_1d(axes))
        if len(axes) != len(metrics):
            raise ValueError("axes must contain one axis per metric")
        fig = axes[0].figure

    for i, (ax, metric) in enumerate(zip(axes, metrics)):
        sns.lineplot(
            data=combined,
            x="step",
            y=metric,
            hue="lambda",
            errorbar="sd",
            estimator="mean",
            n_boot=100,
            legend=(i == len(metrics) - 1),
            ax=ax,
        )
        label = metric.replace("_", " ").title()
        ax.set_title(label)
        ax.set_xlabel("Step")
        ax.set_ylabel(label)

    axes[-1].legend(title=r"$\lambda$", bbox_to_anchor=(1.02, 1), loc="upper left")
    if title:
        fig.suptitle(title, fontsize=13)
    return axes


def save_grouped_plots(
    instances, final_states, output_dir, show_incomplete=False, base_dir=None
):
    """Save energy-memory and time-series plots for each Hamiltonian group."""
    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for h_stem, group in final_states.groupby("h_stem", sort=False):
        ax = plot_energy_memory(group, show_incomplete=show_incomplete)
        ax.figure.savefig(
            output_dir / f"{h_stem}_memory_energy.png", dpi=300, bbox_inches="tight"
        )
        plt.close(ax.figure)

    for h_stem, group in instances.groupby("h_stem", sort=False):
        axes = plot_timeseries_metrics(group, title=h_stem, base_dir=base_dir)
        axes[0].figure.savefig(
            output_dir / f"{h_stem}_timeseries.png", dpi=300, bbox_inches="tight"
        )
        plt.close(axes[0].figure)
