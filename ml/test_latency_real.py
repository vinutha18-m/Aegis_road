"""
Fig 5.5 – REAL latency measurement
Hits the live AegisRoad server 100 times across /predict, /conditions, and /check
and records actual wall-clock round-trip time.

Requirements:
    Server must be running:  uvicorn server:app --host 127.0.0.1 --port 8000
    pip install httpx

Usage:
    python test_latency_real.py
    python test_latency_real.py --url http://127.0.0.1:8000 --n 100
"""

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

try:
    import httpx
except ImportError:
    print("ERROR: httpx not installed.  Run:  pip install httpx")
    sys.exit(1)

import matplotlib.pyplot as plt
import numpy as np

SERVER_DEFAULT = "http://127.0.0.1:8000"

# ── Realistic telemetry payloads covering all five road classes ───────────────
SAMPLE_PAYLOADS = [
    # Smooth Dry
    {"vibration_x": 0.05, "vibration_y": 0.04, "vibration_z": 1.00,
     "speed": 75.0, "wetness": 5.0, "temperature": 28.0, "roughness_index": 0.12},
    # Smooth Wet
    {"vibration_x": 0.09, "vibration_y": 0.08, "vibration_z": 1.03,
     "speed": 55.0, "wetness": 72.0, "temperature": 22.0, "roughness_index": 0.18},
    # Potholes
    {"vibration_x": 0.28, "vibration_y": 0.22, "vibration_z": 1.55,
     "speed": 35.0, "wetness": 40.0, "temperature": 30.0, "roughness_index": 0.70},
    # Rough / Gravel
    {"vibration_x": 0.36, "vibration_y": 0.31, "vibration_z": 1.28,
     "speed": 28.0, "wetness": 20.0, "temperature": 25.0, "roughness_index": 0.80},
    # Icy / Snow
    {"vibration_x": 0.13, "vibration_y": 0.10, "vibration_z": 1.02,
     "speed": 30.0, "wetness": 90.0, "temperature": -5.0, "roughness_index": 0.30},
]


def ping_server(base_url: str, timeout: float = 5.0) -> bool:
    try:
        r = httpx.get(f"{base_url}/check", timeout=timeout)
        return r.status_code == 200
    except Exception:
        return False


def measure_one(client: httpx.Client, base_url: str) -> dict:
    """
    Full pipeline for one test run:
      1. POST /predict  (telemetry → RF classify)
      2. GET  /conditions (hazard map fetch)
    Returns timing breakdown and total.
    """
    payload = random.choice(SAMPLE_PAYLOADS)
    timings = {}

    # Stage 1 – RF telemetry predict
    t0 = time.perf_counter()
    try:
        r = client.post(f"{base_url}/predict", json=payload, timeout=10)
        r.raise_for_status()
    except Exception as e:
        return None
    timings["predict_ms"] = (time.perf_counter() - t0) * 1000

    # Stage 2 – hazard map pull
    t1 = time.perf_counter()
    try:
        r2 = client.get(f"{base_url}/conditions", timeout=10)
        r2.raise_for_status()
    except Exception:
        timings["conditions_ms"] = 0.0
    else:
        timings["conditions_ms"] = (time.perf_counter() - t1) * 1000

    timings["total_ms"] = timings["predict_ms"] + timings["conditions_ms"]
    return timings


def run_latency_test(base_url: str, n: int = 100) -> list:
    print(f"\nPinging server at {base_url} ...")
    if not ping_server(base_url):
        print(
            "\nERROR: Server not reachable.\n"
            "Start it first with:\n"
            "  cd road-condition-dashboard/ml\n"
            "  uvicorn server:app --host 127.0.0.1 --port 8000\n"
        )
        sys.exit(1)

    print(f"Server OK. Running {n} test requests ...\n")
    results = []
    with httpx.Client() as client:
        for i in range(n):
            r = measure_one(client, base_url)
            if r:
                results.append(r)
                if (i + 1) % 10 == 0:
                    done = len(results)
                    avg = statistics.mean(x["total_ms"] for x in results)
                    print(f"  [{done:>3}/{n}]  running avg total = {avg:.1f} ms")
            else:
                print(f"  [RUN {i+1}] FAILED – skipped")

    return results


def print_summary(results: list):
    totals = [r["total_ms"]  for r in results]
    pred   = [r["predict_ms"] for r in results]
    cond   = [r["conditions_ms"] for r in results]

    print("\n" + "="*55)
    print("  REAL END-TO-END LATENCY SUMMARY")
    print("="*55)
    print(f"  Runs completed  : {len(results)}")
    print(f"  /predict   mean : {statistics.mean(pred):.1f} ms  "
          f"(std {statistics.stdev(pred):.1f})")
    print(f"  /conditions mean: {statistics.mean(cond):.1f} ms  "
          f"(std {statistics.stdev(cond):.1f})")
    print(f"  Total      mean : {statistics.mean(totals):.1f} ms  "
          f"(std {statistics.stdev(totals):.1f})")
    print(f"  P50             : {np.percentile(totals, 50):.1f} ms")
    print(f"  P95             : {np.percentile(totals, 95):.1f} ms")
    print(f"  P99             : {np.percentile(totals, 99):.1f} ms")
    print(f"  Min / Max       : {min(totals):.1f} / {max(totals):.1f} ms")
    print("="*55)


def plot_fig55(results: list, out: str = "fig5_5_latency_histogram.png"):
    totals  = np.array([r["total_ms"]    for r in results])
    pred_ms = np.array([r["predict_ms"]  for r in results])
    cond_ms = np.array([r["conditions_ms"] for r in results])

    mean_t = totals.mean()
    p95_t  = np.percentile(totals, 95)

    plt.rcParams.update({
        "figure.facecolor": "#0f172a", "axes.facecolor": "#1e293b",
        "axes.edgecolor": "#334155",   "axes.labelcolor": "#e2e8f0",
        "xtick.color": "#94a3b8",      "ytick.color": "#94a3b8",
        "text.color": "#e2e8f0",       "grid.color": "#334155",
        "grid.linestyle": "--",        "grid.alpha": 0.5,
        "legend.facecolor": "#1e293b", "legend.edgecolor": "#475569",
    })

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # ── Left: Total latency histogram ──
    ax = axes[0]
    n_bins = 20
    counts, bins, patches = ax.hist(totals, bins=n_bins,
                                    color="#38bdf8", edgecolor="#0f172a", alpha=0.85)
    for patch, left in zip(patches, bins[:-1]):
        if left >= p95_t:
            patch.set_facecolor("#ef4444"); patch.set_alpha(0.75)

    ax.axvline(mean_t, color="#22c55e", linestyle="--", lw=1.8,
               label=f"Mean = {mean_t:.1f} ms")
    ax.axvline(p95_t,  color="#f59e0b", linestyle=":",  lw=1.8,
               label=f"P95  = {p95_t:.1f} ms")
    ax.set_xlabel("End-to-End Latency (ms)", fontsize=11)
    ax.set_ylabel("Frequency", fontsize=11)
    ax.set_title("Fig 5.5 – Real End-to-End Latency Distribution\n"
                 f"(n={len(results)} live server requests)", fontsize=11)
    ax.legend(fontsize=10); ax.grid(axis="y")
    ax.text(0.97, 0.94,
            f"Mean: {mean_t:.1f} ms\nStd:  {totals.std():.1f} ms\nP95:  {p95_t:.1f} ms",
            transform=ax.transAxes, ha="right", va="top", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#1e293b",
                      edgecolor="#475569", alpha=0.9))

    # ── Right: Stacked component breakdown ──
    ax2 = axes[1]
    x = np.arange(len(results))
    ax2.stackplot(x, pred_ms, cond_ms,
                  labels=["POST /predict (RF classify)", "GET /conditions"],
                  colors=["#38bdf8", "#f59e0b"], alpha=0.8)
    ax2.set_xlabel("Request Number", fontsize=11)
    ax2.set_ylabel("Latency (ms)", fontsize=11)
    ax2.set_title("Per-Request Component Breakdown\n(stacked)", fontsize=11)
    ax2.legend(fontsize=9, loc="upper right"); ax2.grid(axis="y")

    fig.tight_layout()
    fig.savefig(out, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"\n[OK] Figure saved: {out}")


def save_raw(results: list, out: str = "latency_real_data.json"):
    Path(out).write_text(json.dumps(results, indent=2))
    print(f"[OK] Raw measurements saved: {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=SERVER_DEFAULT)
    parser.add_argument("--n",   type=int, default=100)
    parser.add_argument("--out", default="fig5_5_latency_histogram.png")
    args = parser.parse_args()

    results = run_latency_test(args.url, args.n)
    print_summary(results)
    save_raw(results)
    plot_fig55(results, args.out)
