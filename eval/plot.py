import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_NUMERIC_CHANNELS = ["latency_ms", "recall_at_k", "reciprocal_rank"]

_VLM_PROMPT_TEMPLATE = """You are looking at a chart from a retrieval benchmark run.
Channels plotted (one per row, shared x-axis = query index): {channels}.
Arm: {arm_name}. Corpus: {corpus_name}.
Describe in 2-3 sentences what the trends across these channels imply
about this arm's behavior on this corpus. Do not invent numbers not
visible in the chart; if a trend isn't visible, say so."""


def load_run_csv(csv_path: Path) -> dict[str, list[str]]:
    columns: dict[str, list[str]] = {}
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for key, value in row.items():
                columns.setdefault(key, []).append(value)
    return columns


def plot_multichannel(csv_path: Path, output_path: Path) -> Path:
    columns = load_run_csv(csv_path)
    if "query_id" not in columns:
        raise ValueError(f"{csv_path} has no query_id column")
    query_ids = [int(q) for q in columns["query_id"]]
    channels = [c for c in _NUMERIC_CHANNELS if c in columns]
    if not channels:
        raise ValueError(f"no known numeric channels found in {csv_path}")

    fig, axes = plt.subplots(
        len(channels), 1, sharex=True, figsize=(8, 2.5 * len(channels))
    )
    if len(channels) == 1:
        axes = [axes]
    for ax, channel in zip(axes, channels):
        values = [float(v) for v in columns[channel]]
        ax.plot(query_ids, values, marker="o")
        ax.set_ylabel(channel)
    axes[-1].set_xlabel("query_id")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def vlm_describe(
    image_path: Path, arm_name: str, corpus_name: str, channels: list[str]
) -> str:
    raise NotImplementedError(
        "VLM description layer not wired up — model/API choice still needed, "
        "see docs/DECISIONS.md"
    )
