"""Plot measured Qwen4 output-token speed against filled context on the Mini."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_results(path: Path) -> list[dict]:
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("schema") != "research5.qwen4-decode-benchmark.v1":
        raise ValueError("Unrecognized Qwen4 benchmark schema")
    samples = report.get("samples")
    if not isinstance(samples, list) or not samples:
        raise ValueError("Benchmark has no samples")
    for sample in samples:
        if sample.get("cache_type") not in {"f16", "q8_0"}:
            raise ValueError("Unknown cache type")
        if sample.get("run_kind") not in {"baseline", "mtp2", "mtp3"}:
            raise ValueError("Unknown generation mode")
        context = sample.get("filled_context_tokens")
        allocation = sample.get("context_allocation")
        generated = sample.get("generated_tokens")
        seconds = sample.get("decode_seconds")
        if (
            not isinstance(context, int) or context < 1000
            or not isinstance(allocation, int) or allocation < context
            or not isinstance(generated, int) or generated < 256
            or not isinstance(seconds, (int, float)) or seconds <= 0
        ):
            raise ValueError("A point needs filled context and 256+ generated tokens")
        sample["measured_tps"] = generated / seconds
    return samples


def plot(samples: list[dict], path: Path) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "figure.facecolor": "#121819",
        "axes.facecolor": "#1b2223",
        "axes.edgecolor": "#61706e",
        "axes.labelcolor": "#e7efea",
        "text.color": "#eef3ed",
        "xtick.color": "#b2c3be",
        "ytick.color": "#b2c3be",
    })
    fig, ax = plt.subplots(figsize=(11, 5.8), dpi=170)
    styles = {
        ("f16", "baseline"): ("#f6b866", "f16 · standard"),
        ("f16", "mtp2"): ("#83c7c4", "f16 · MTP 2"),
        ("q8_0", "baseline"): ("#ab9ce3", "Q8 · standard"),
        ("q8_0", "mtp2"): ("#7aaddb", "Q8 · MTP 2"),
    }
    for (cache, mode), (color, label) in styles.items():
        points = sorted((row for row in samples
                         if row["cache_type"] == cache and row["run_kind"] == mode),
                        key=lambda row: row["filled_context_tokens"])
        if not points:
            continue
        xs = [row["filled_context_tokens"] for row in points]
        ys = [row["measured_tps"] for row in points]
        ax.plot(xs, ys, color=color, marker="o", linewidth=2.5,
                markersize=8, label=label)
        for row in points:
            ax.annotate(f"{row['measured_tps']:.1f}",
                        (row["filled_context_tokens"], row["measured_tps"]),
                        xytext=(0, 10), textcoords="offset points", ha="center",
                        color=color, fontweight="bold")

    ax.set_xscale("log", base=2)
    ticks = {row["filled_context_tokens"]: row["context_allocation"]
             for row in samples if row["run_kind"] == "baseline"}
    if not ticks:
        ticks = {row["filled_context_tokens"]: row["context_allocation"]
                 for row in samples}
    xs = sorted(ticks)
    ax.set_xticks(xs, ["1M" if ticks[x] == 1048576
                       else f"{ticks[x] // 1024}k" for x in xs])
    ax.set_ylabel("Generated tokens per second")
    ax.set_xlabel("Context window (filled close to its limit)")
    ax.grid(alpha=0.14, color="#d8e8df")
    ax.set_ylim(bottom=0)
    ax.legend(loc="best", frameon=False)
    fig.suptitle("Qwen4 output speed on the Mac Mini", x=0.12, ha="left",
                 fontsize=20, fontweight="bold")
    fig.text(0.12, 0.91, "Unsloth UD-Q4_K_XL · Apple M5 Pro · 64 GiB unified memory",
             color="#b7c7c2")
    fig.text(0.12, 0.04,
             "512 generated tokens per point · Prompt prefill excluded · MTP changes output at 32k",
             color="#9badab", fontsize=9)
    fig.subplots_adjust(left=0.12, right=0.96, bottom=0.20, top=0.83)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plot(read_results(args.input), args.output)


if __name__ == "__main__":
    main()
