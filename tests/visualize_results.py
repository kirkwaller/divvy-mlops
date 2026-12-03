"""
Generate presentation-ready API testing and performance visualizations.

Run from the repository root:
    python tests/visualize_results.py
"""

from pathlib import Path
import xml.etree.ElementTree as ET

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

BLUE = "#2563EB"
GREEN = "#16A34A"
RED = "#DC2626"
ORANGE = "#EA580C"
PURPLE = "#9333EA"
DARK = "#1E293B"
GRAY = "#64748B"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "axes.edgecolor": "#CBD5E1",
    "grid.color": "#E2E8F0",
    "grid.alpha": 0.8,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "text.color": DARK,
    "axes.labelcolor": DARK,
    "xtick.color": GRAY,
    "ytick.color": GRAY,
})


# --------------------------------------------------
# 2. Load experimental results
# --------------------------------------------------

def read_pytest_report(filename):
    root = ET.parse(REPORTS / filename).getroot()
    cases = list(root.iter("testcase"))

    total = len(cases)

    if total == 0:
        raise ValueError(f"No test cases found in {filename}")

    passed = sum(
        case.find("failure") is None
        and case.find("error") is None
        and case.find("skipped") is None
        for case in cases
    )

    return {
        "total": total,
        "passed": passed,
        "pass_rate": 100 * passed / total,
    }


baseline = read_pytest_report(
    "api_validation_baseline.xml"
)

improved = read_pytest_report(
    "api_validation_improved.xml"
)

functional = read_pytest_report(
    "api_test_suite.xml"
)

latency = pd.read_csv(
    REPORTS / "api_latency.csv"
)

batch = pd.read_csv(
    REPORTS / "api_batch_scalability.csv"
).sort_values("batch_size")

concurrent = pd.read_csv(
    REPORTS / "api_concurrent_load.csv"
).sort_values("concurrent_workers")


# --------------------------------------------------
# 3. Calculate headline metrics
# --------------------------------------------------

all_benchmarks = pd.concat(
    [latency, batch, concurrent],
    ignore_index=True
)

total_requests = int(all_benchmarks["requests"].sum())

successful_requests = int(
    all_benchmarks["successful_requests"].sum()
)

success_rate = (
    100 * successful_requests / total_requests
)

mean_latency = latency["mean_latency_ms"].iloc[0]

peak_batch = batch.loc[
    batch["predictions_per_second"].idxmax()
]

peak_concurrent = concurrent.loc[
    concurrent["requests_per_second"].idxmax()
]

validation_improvement = (
    improved["pass_rate"] - baseline["pass_rate"]
)


# --------------------------------------------------
# 4. Create figure
# --------------------------------------------------

fig, axes = plt.subplots(2, 2, figsize=(15, 10))

fig.subplots_adjust(
    left=0.08,
    right=0.96,
    top=0.81,
    bottom=0.10,
    hspace=0.48,
    wspace=0.28,
)

fig.suptitle(
    "Divvy Demand API | Testing & Performance",
    fontsize=24,
    fontweight="bold",
    y=0.97,
)

fig.text(
    0.5, 0.925,
    "Functional reliability, batch inference and concurrent load testing",
    ha="center",
    fontsize=12,
    color=GRAY,
)

# Headline metrics

kpis = [
    (
        f'{functional["passed"]}/{functional["total"]}',
        "Functional tests passed",
    ),
    (
        f"{mean_latency:.2f} ms",
        "Mean response latency",
    ),
    (
        f"{success_rate:.0f}%",
        "Benchmark success rate",
    ),
]

for x, (value, label) in zip(
    [0.20, 0.50, 0.80], kpis
):
    fig.text(
        x, 0.875, value,
        ha="center",
        fontsize=23,
        fontweight="bold",
        color=BLUE,
    )

    fig.text(
        x, 0.845, label,
        ha="center",
        fontsize=11,
        color=GRAY,
    )


# --------------------------------------------------
# 5. Panel A: Input validation improvement
# --------------------------------------------------

ax = axes[0, 0]

rates = [
    baseline["pass_rate"],
    improved["pass_rate"],
]

bars = ax.bar(
    ["Baseline", "Improved"],
    rates,
    color=[RED, GREEN],
    width=0.48,
)

for bar, result in zip(bars, [baseline, improved]):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 3,
        f'{result["pass_rate"]:.1f}%\n'
        f'({result["passed"]}/{result["total"]})',
        ha="center",
        fontweight="bold",
        fontsize=11,
    )

ax.set_title(
    "A. Input Validation Improvement",
    loc="left",
)

ax.set_ylabel("Test pass rate")
ax.set_ylim(0, 125)
ax.set_yticks([0, 25, 50, 75, 100])
ax.yaxis.set_major_formatter(PercentFormatter(100))
ax.grid(axis="y")

ax.text(
    0.5, -0.17,
    f"+{validation_improvement:.1f} percentage points",
    transform=ax.transAxes,
    ha="center",
    color=GREEN,
    fontweight="bold",
)


# --------------------------------------------------
# 6. Panel B: Batch scalability
# --------------------------------------------------

ax = axes[0, 1]

batch_labels = [
    f"{int(n):,}" for n in batch["batch_size"]
]

bars = ax.bar(
    batch_labels,
    batch["predictions_per_second"],
    color=BLUE,
    width=0.6,
)

for bar in bars:
    height = bar.get_height()

    ax.text(
        bar.get_x() + bar.get_width() / 2,
        height + peak_batch["predictions_per_second"] * 0.025,
        f"{height:,.0f}",
        ha="center",
        fontsize=9,
        fontweight="bold",
    )

ax.set_title("B. Batch Inference Scalability", loc="left")
ax.set_xlabel("Observations per request")
ax.set_ylabel("Predictions per second")
ax.set_ylim(
    0, peak_batch["predictions_per_second"] * 1.18
)

ax.yaxis.set_major_formatter(
    FuncFormatter(lambda x, _: f"{x:,.0f}")
)

ax.grid(axis="y")


# --------------------------------------------------
# 7. Panel C: Concurrent throughput
# --------------------------------------------------

ax = axes[1, 0]

workers = concurrent["concurrent_workers"]

ax.plot(
    workers,
    concurrent["requests_per_second"],
    color=BLUE,
    marker="o",
    linewidth=2.5,
    markersize=7,
)

ax.scatter(
    peak_concurrent["concurrent_workers"],
    peak_concurrent["requests_per_second"],
    color=GREEN,
    s=100,
    zorder=5,
)

ax.annotate(
    f'Peak: {peak_concurrent["requests_per_second"]:.0f} req/s',
    xy=(
        peak_concurrent["concurrent_workers"],
        peak_concurrent["requests_per_second"],
    ),
    xytext=(10, 22),
    textcoords="offset points",
    fontsize=10,
    fontweight="bold",
    color=GREEN,
    arrowprops={"arrowstyle": "-", "color": GREEN},
)

ax.set_title("C. Concurrent Request Throughput", loc="left")
ax.set_xlabel("Concurrent client workers")
ax.set_ylabel("Requests per second")
ax.set_xticks(workers)
ax.set_ylim(
    0, concurrent["requests_per_second"].max() * 1.25
)
ax.grid(axis="y")


# --------------------------------------------------
# 8. Panel D: Concurrent latency
# --------------------------------------------------

ax = axes[1, 1]

for column, label, color in [
    ("mean_latency_ms", "Mean", BLUE),
    ("p95_latency_ms", "P95", ORANGE),
    ("p99_latency_ms", "P99", PURPLE),
]:
    ax.plot(
        workers,
        concurrent[column],
        marker="o",
        linewidth=2.2,
        markersize=6,
        label=label,
        color=color,
    )

ax.set_title("D. Latency Under Concurrent Load", loc="left")
ax.set_xlabel("Concurrent client workers")
ax.set_ylabel("Response latency (ms)")
ax.set_xticks(workers)
ax.set_ylim(bottom=0)
ax.grid(axis="y")
ax.legend(frameon=False, loc="upper left")


# --------------------------------------------------
# 9. Footer and export
# --------------------------------------------------

fig.text(
    0.5, 0.035,
    f"Local Dockerized FastAPI deployment | "
    f"{successful_requests:,}/{total_requests:,} "
    "benchmark requests successful | "
    "Synthetic workloads, excluding warm-up",
    ha="center",
    fontsize=10,
    color=GRAY,
)

png_path = REPORTS / "api_performance.png"
pdf_path = REPORTS / "api_performance.pdf"

fig.savefig(png_path, dpi=300, bbox_inches="tight")
fig.savefig(pdf_path, bbox_inches="tight")

plt.close(fig)

print("\nAPI TESTING & PERFORMANCE SUMMARY")
print("=" * 55)

print(
    f'Baseline validation: '
    f'{baseline["passed"]}/{baseline["total"]} '
    f'({baseline["pass_rate"]:.1f}%)'
)

print(
    f'Improved validation: '
    f'{improved["passed"]}/{improved["total"]} '
    f'({improved["pass_rate"]:.1f}%)'
)

print(
    f'Functional tests: '
    f'{functional["passed"]}/{functional["total"]}'
)

print(f"Mean latency: {mean_latency:.2f} ms")

print(
    f"Benchmark requests: "
    f"{successful_requests:,}/{total_requests:,}"
)

print(
    f'Peak batch throughput: '
    f'{peak_batch["predictions_per_second"]:,.0f} predictions/sec'
)

print(
    f'Peak concurrent throughput: '
    f'{peak_concurrent["requests_per_second"]:.2f} requests/sec'
)

print(
    f'Peak throughput workers: '
    f'{int(peak_concurrent["concurrent_workers"])}'
)

print("\nSaved visualizations:")
print(png_path)
print(pdf_path)
