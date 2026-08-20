"""
Fig 5.6 – REAL rerouting data from roads.db
Reads actual potholes + flood_vulnerability records, defines two real
Bangalore route corridors (Ramaiah → Yeshwanthpur), counts how many
real hazards fall within proximity of each, and plots Fig 5.6.

No fabricated numbers — every hazard count comes from roads.db.

Usage:
    python test_db_rerouting_real.py
    python test_db_rerouting_real.py --db roads.db --radius 1500
"""

import argparse
import json
import math
import sqlite3
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


# ── Haversine distance (metres) ───────────────────────────────────────────────

def haversine_m(lat1, lon1, lat2, lon2):
    R = 6_371_000
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi  = math.radians(lat2 - lat1)
    dlam  = math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlam/2)**2
    return R * 2 * math.asin(math.sqrt(a))


def min_dist_to_polyline(point_lat, point_lon, waypoints):
    """Minimum distance (m) from a point to the nearest waypoint on a route."""
    return min(haversine_m(point_lat, point_lon, wlat, wlon)
               for wlat, wlon in waypoints)


# ── Real route corridors (Ramaiah → Yeshwanthpur, Bangalore) ─────────────────
# Route A – Direct via Tumkur Road / NH-75
ROUTE_A = [
    (13.0247, 77.5587),   # MS Ramaiah campus gate
    (13.0190, 77.5570),   # Mathikere
    (13.0080, 77.5530),   # Yeshwanthpur Signal
    (12.9985, 77.5510),   # Yeshwanthpur Railway Station
    (12.9900, 77.5490),   # Tumkur Rd junction
]

# Route B – Detour via Hebbal Flyover & Outer Ring Road
ROUTE_B = [
    (13.0247, 77.5587),   # MS Ramaiah campus gate
    (13.0400, 77.5900),   # Hebbal Flyover
    (13.0350, 77.6050),   # Outer Ring Road North
    (13.0100, 77.6000),   # ORR bend
    (12.9985, 77.5510),   # Yeshwanthpur Railway Station
    (12.9900, 77.5490),   # Tumkur Rd junction
]

ROUTE_NAMES = ["Route A\n(Direct via Tumkur Rd)", "Route B\n(Detour via Hebbal/ORR)"]


def load_hazards(db_path: str) -> list:
    conn = sqlite3.connect(db_path)
    cur  = conn.cursor()

    hazards = []

    # Real potholes
    cur.execute("SELECT lat, lon, severity, depth_cm, condition FROM potholes")
    for lat, lon, severity, depth, cond in cur.fetchall():
        hazards.append({
            "lat": lat, "lon": lon,
            "type": "pothole",
            "severity": severity or "MEDIUM",
            "depth_cm": depth or 0,
            "source": "potholes table",
        })

    # Real flood-vulnerable road segments
    cur.execute("""
        SELECT lat, lon, road_name, blockage_likelihood, historic_floods
        FROM flood_vulnerability
        WHERE blockage_likelihood >= 0.4
    """)
    for lat, lon, name, likelihood, floods in cur.fetchall():
        hazards.append({
            "lat": lat, "lon": lon,
            "type": "flood_zone",
            "severity": "SEVERE" if likelihood >= 0.85 else "MEDIUM",
            "blockage_likelihood": likelihood,
            "historic_floods": floods,
            "source": "flood_vulnerability table",
        })

    conn.close()
    return hazards


def count_hazards_on_route(hazards: list, route_waypoints: list,
                            radius_m: float) -> dict:
    counts = {"SEVERE": 0, "MEDIUM": 0, "total": 0, "details": []}
    for h in hazards:
        d = min_dist_to_polyline(h["lat"], h["lon"], route_waypoints)
        if d <= radius_m:
            counts[h["severity"]] += 1
            counts["total"] += 1
            counts["details"].append({**h, "dist_to_route_m": round(d, 1)})
    return counts


def print_summary(results: dict, radius_m: float):
    print(f"\n{'='*60}")
    print(f"  REAL REROUTING ANALYSIS  (radius = {radius_m:.0f} m)")
    print(f"{'='*60}")
    for route_name, data in results.items():
        print(f"\n  {route_name}")
        print(f"    Total hazards : {data['total']}")
        print(f"    SEVERE        : {data['SEVERE']}")
        print(f"    MEDIUM        : {data['MEDIUM']}")
        if data["details"]:
            for d in data["details"]:
                print(f"      • [{d['type']:12s}] {d['severity']:6s}  "
                      f"{d['dist_to_route_m']:.0f} m from route  "
                      f"({d.get('source','')})")


def plot_fig56(results: dict, hazards: list, radius_m: float,
               out: str = "fig5_6_rerouting_simulation.png"):

    route_labels  = list(results.keys())
    total_counts  = [results[r]["total"]  for r in route_labels]
    severe_counts = [results[r]["SEVERE"] for r in route_labels]
    medium_counts = [results[r]["MEDIUM"] for r in route_labels]

    plt.rcParams.update({
        "figure.facecolor": "#0f172a", "axes.facecolor": "#1e293b",
        "axes.edgecolor": "#334155",   "axes.labelcolor": "#e2e8f0",
        "xtick.color": "#94a3b8",      "ytick.color": "#94a3b8",
        "text.color": "#e2e8f0",       "grid.color": "#334155",
        "grid.linestyle": "--",        "grid.alpha": 0.5,
        "legend.facecolor": "#1e293b", "legend.edgecolor": "#475569",
    })

    fig, (ax_map, ax_bar) = plt.subplots(1, 2, figsize=(14, 6))

    # ── Left: Map view ──
    ax_map.set_facecolor("#1e293b")
    all_lats = [p[0] for p in ROUTE_A + ROUTE_B]
    all_lons = [p[1] for p in ROUTE_A + ROUTE_B]
    all_lats += [h["lat"] for h in hazards]
    all_lons += [h["lon"] for h in hazards]

    ax_map.plot([p[1] for p in ROUTE_A], [p[0] for p in ROUTE_A],
                "o-", color="#38bdf8", lw=2.5, ms=6, label="Route A (Direct)")
    ax_map.plot([p[1] for p in ROUTE_B], [p[0] for p in ROUTE_B],
                "s--", color="#f59e0b", lw=2.5, ms=6, label="Route B (Detour)")

    for h in hazards:
        colour = "#ef4444" if h["severity"] == "SEVERE" else "#fb923c"
        marker = "X" if h["type"] == "pothole" else "^"
        ax_map.scatter(h["lon"], h["lat"], c=colour, s=130,
                       marker=marker, zorder=5, edgecolors="#0f172a", lw=0.8)

    ax_map.set_xlabel("Longitude", fontsize=10)
    ax_map.set_ylabel("Latitude",  fontsize=10)
    ax_map.set_title("Real Hazard Locations\n(from roads.db)", fontsize=11)

    legend_handles = [
        mpatches.Patch(color="#38bdf8", label="Route A – Direct"),
        mpatches.Patch(color="#f59e0b", label="Route B – Detour"),
        plt.scatter([], [], c="#ef4444", marker="X", s=80, label="Pothole (SEVERE)"),
        plt.scatter([], [], c="#fb923c", marker="X", s=80, label="Pothole (MEDIUM)"),
        plt.scatter([], [], c="#ef4444", marker="^", s=80, label="Flood Zone (SEVERE)"),
        plt.scatter([], [], c="#fb923c", marker="^", s=80, label="Flood Zone (MEDIUM)"),
    ]
    ax_map.legend(handles=legend_handles, fontsize=8, loc="lower right")
    ax_map.grid(True, alpha=0.3)

    # ── Right: Hazard count bar chart ──
    x  = np.arange(len(route_labels))
    w  = 0.3
    b1 = ax_bar.bar(x - w/2, severe_counts, w, label="SEVERE",
                    color="#ef4444", edgecolor="#0f172a", alpha=0.9)
    b2 = ax_bar.bar(x + w/2, medium_counts, w, label="MEDIUM",
                    color="#fb923c", edgecolor="#0f172a", alpha=0.9)

    for bar, val in [(b, v) for bars, vals in [(b1, severe_counts), (b2, medium_counts)]
                     for b, v in zip(bars, vals)]:
        if val > 0:
            ax_bar.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                        str(val), ha="center", fontsize=11, fontweight="bold")

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(route_labels, fontsize=9.5)
    ax_bar.set_ylabel("Real Hazard Count (from DB)", fontsize=11)
    ax_bar.set_title(f"Fig 5.6 – Real Hazard Count per Route\n"
                     f"(radius = {radius_m:.0f} m from route corridor)", fontsize=11)
    ax_bar.legend(fontsize=10)
    ax_bar.grid(axis="y", alpha=0.4)
    ax_bar.set_ylim(0, max(total_counts or [1]) + 2)

    # Reduction annotation
    if total_counts[0] > 0:
        pct = (total_counts[0] - total_counts[1]) / total_counts[0] * 100
        mid_x = (x[0] + x[1]) / 2
        ax_bar.annotate(
            f"Detour cuts\nhazards by\n{pct:.0f}%",
            xy=(x[1], total_counts[1]),
            xytext=(mid_x + 0.05, max(total_counts) * 0.6),
            arrowprops=dict(arrowstyle="->", color="#22c55e"),
            fontsize=9, color="#22c55e", ha="center",
        )

    fig.suptitle("Fig 5.6 – Rerouting Simulation: Real DB Hazard Data\n"
                 "Ramaiah → Yeshwanthpur (Bangalore)",
                 fontsize=11, y=1.01)
    fig.tight_layout()
    fig.savefig(out, dpi=180, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    print(f"\n[OK] Figure saved: {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--db",     default="roads.db")
    parser.add_argument("--radius", type=float, default=1500,
                        help="Proximity radius in metres to include a hazard")
    parser.add_argument("--out",    default="fig5_6_rerouting_simulation.png")
    args = parser.parse_args()

    print(f"\nLoading hazards from {args.db} ...")
    hazards = load_hazards(args.db)
    print(f"  {len(hazards)} total hazards loaded "
          f"({sum(1 for h in hazards if h['type']=='pothole')} potholes, "
          f"{sum(1 for h in hazards if h['type']=='flood_zone')} flood zones)")

    routes = {
        ROUTE_NAMES[0]: ROUTE_A,
        ROUTE_NAMES[1]: ROUTE_B,
    }

    results = {}
    for name, waypoints in routes.items():
        results[name] = count_hazards_on_route(hazards, waypoints, args.radius)

    print_summary(results, args.radius)

    # Save raw results
    raw_out = {k: {**v, "details": v["details"]} for k, v in results.items()}
    Path("rerouting_real_data.json").write_text(json.dumps(raw_out, indent=2))
    print("[OK] Raw data saved: rerouting_real_data.json")

    plot_fig56(results, hazards, args.radius, args.out)
