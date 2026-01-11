#!/usr/bin/env python3

import argparse
import csv
import os
import statistics
from collections import defaultdict

import matplotlib.pyplot as plt


def _percentile(values, pct):
    if not values:
        return None
    values = sorted(values)
    if len(values) == 1:
        return values[0]
    rank = (len(values) - 1) * (pct / 100.0)
    lo = int(rank)
    hi = min(lo + 1, len(values) - 1)
    frac = rank - lo
    return values[lo] + (values[hi] - values[lo]) * frac


def load_series(path: str) -> dict:
    data = defaultdict(list)
    with open(path, "r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            prompt_len = row.get("prompt_len")
            first_ms = row.get("first_ms")
            if not prompt_len or not first_ms:
                continue
            try:
                prompt_len = int(prompt_len)
                first_ms = float(first_ms)
            except ValueError:
                continue
            data[prompt_len].append(first_ms)
    return data


def _plot(series, prompt_lens, labels, output, ylabel, title):
    x = list(range(len(prompt_lens)))
    width = 0.8 / max(1, len(series))

    fig, ax = plt.subplots(figsize=(10, 6))
    for idx, (label, data) in enumerate(zip(labels, series)):
        heights = [data.get(pl, 0.0) for pl in prompt_lens]
        offsets = [i + (idx - (len(series) - 1) / 2) * width for i in x]
        ax.bar(offsets, heights, width=width, label=label)

    ax.set_xticks(x)
    ax.set_xticklabels([str(pl) for pl in prompt_lens])
    ax.set_xlabel("Prompt length")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    print(f"Wrote {output}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Plot first_ms vs prompt_len from latency CSV files."
    )
    parser.add_argument(
        "csvs",
        nargs="+",
        help="CSV files to plot (expects prompt_len, first_ms columns).",
    )
    parser.add_argument(
        "--labels",
        nargs="*",
        default=None,
        help="Optional labels (same count as csvs).",
    )
    parser.add_argument(
        "--median-output",
        default="sglang_pd_latency_first_ms_median.png",
        help="Output plot image path for median.",
    )
    parser.add_argument(
        "--p99-output",
        default="sglang_pd_latency_first_ms_p99.png",
        help="Output plot image path for p99.",
    )
    args = parser.parse_args()

    labels = args.labels
    if labels and len(labels) != len(args.csvs):
        raise SystemExit("labels count must match csvs count")
    if not labels:
        labels = [os.path.basename(path) for path in args.csvs]

    series = []
    prompt_lens = set()
    for path in args.csvs:
        data = load_series(path)
        series.append(data)
        prompt_lens.update(data.keys())

    if not prompt_lens:
        raise SystemExit("No prompt_len/first_ms data found.")

    prompt_lens = sorted(pl for pl in prompt_lens if pl != 0)

    median_series = []
    p99_series = []
    for data in series:
        med = {}
        p99 = {}
        for pl in prompt_lens:
            values = data.get(pl, [])
            if not values:
                continue
            med[pl] = statistics.median(values)
            p99[pl] = _percentile(values, 99)
        median_series.append(med)
        p99_series.append(p99)

    _plot(
        median_series,
        prompt_lens,
        labels,
        args.median_output,
        "First token latency (ms)",
        "First token latency by prompt length (median)",
    )
    _plot(
        p99_series,
        prompt_lens,
        labels,
        args.p99_output,
        "First token latency (ms)",
        "First token latency by prompt length (p99)",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
