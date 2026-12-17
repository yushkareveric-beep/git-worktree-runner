#!/usr/bin/env python3
"""Validate and summarise render.py output in one pass.

Usage: analyze.py OUT_DIR CALIB_JSON

Prints a compact summary (meant to be read by an agent or a person) and writes
OUT_DIR/report.md and OUT_DIR/speed_hist.png. Reads the CSVs itself so nobody
has to load them into a conversation.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

out_dir, calib = sys.argv[1], sys.argv[2]
cal = json.load(open(calib))
tr = pd.read_csv(os.path.join(out_dir, "tracks.csv"))
sm = pd.read_csv(os.path.join(out_dir, "samples.csv"))
sp = sm.dropna(subset=["kph"])
kerb, lane_w = cal.get("kerb_x_m"), cal["lane_w_m"]

checks = []


def check(name, ok, detail):
    checks.append((name, "PASS" if ok else "FAIL", detail))


# 1. stopped vehicles read near zero
med = sp.groupby("track_id")["kph"].median()
check("stopped vehicles read near 0", (med < 3).any(),
      f"{int((med < 3).sum())} tracks with median <3 km/h")
# 2. plausible range
check("speeds plausible (<= 90 km/h urban)", sp["kph"].max() <= 90,
      f"max {sp['kph'].max():.0f} km/h")
# 3. vehicles inside the road
if kerb is not None:
    off = tr[(tr["mean_world_x_m"] > kerb + 0.5)]
    check("vehicles inside road (left of kerb)", off.empty, f"{len(off)} tracks beyond kerb")
    k_lanes = kerb / lane_w
    check("kerb at whole number of lanes", abs(k_lanes - round(k_lanes)) < 0.15,
          f"kerb = {k_lanes:.2f} lanes")
# 4. speed jumps: >15 km/h change within 0.5 s
jumps = []
for tid, g in sp.sort_values("t_s").groupby("track_id"):
    k, t = g["kph"].to_numpy(), g["t_s"].to_numpy()
    for i in range(len(k)):
        j = np.searchsorted(t, t[i] + 0.5)
        if j < len(k) and abs(k[j] - k[i]) > 15:
            jumps.append(int(tid))
            break
check("no speed jumps >15 km/h in 0.5 s", not jumps, f"tracks: {jumps[:10]}")
# 5. coverage
cov = len(sp) / max(len(sm), 1)
check("speed coverage", cov > 0.3, f"{cov:.0%} of detections have a speed")

moving = sp[sp["kph"] >= 5]
summary = {
    "duration_s": round(sm["t_s"].max(), 2),
    "tracks": len(tr),
    "by_class": tr["class"].value_counts().to_dict(),
    "by_lane_from_kerb": tr["lane_from_kerb"].value_counts().sort_index().to_dict(),
    "kph_median_moving": round(moving["kph"].median(), 1) if len(moving) else None,
    "kph_p85_moving": round(moving["kph"].quantile(0.85), 1) if len(moving) else None,
    "kph_max": round(sp["kph"].max(), 1) if len(sp) else None,
    "share_stopped": round((sp["kph"] < 5).mean(), 2) if len(sp) else None,
    "fastest": tr.dropna(subset=["max_kph"]).nlargest(3, "max_kph")[
        ["track_id", "class", "max_kph", "lane_from_kerb"]].to_dict("records"),
}
by_lane = sp.merge(tr[["track_id", "lane_from_kerb"]], on="track_id").groupby(
    "lane_from_kerb")["kph"].median().round(1).to_dict()
summary["median_kph_by_lane"] = by_lane

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.hist(tr["avg_kph"].dropna(), bins=range(0, 65, 5), color="#3a7")
    ax.set_xlabel("average speed per vehicle (km/h)")
    ax.set_ylabel("vehicles")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "speed_hist.png"), dpi=120)
except ImportError:
    pass

unc = "±5%" if cal.get("measured_distance") else "±20% (scale from assumed lane width / dash period)"
with open(os.path.join(out_dir, "report.md"), "w") as f:
    f.write(f"# Traffic speed report - {cal.get('video', '')}\n\n")
    f.write(f"Uncertainty: {unc}\n\n## Summary\n\n")
    for k, v in summary.items():
        f.write(f"- **{k}**: {v}\n")
    f.write("\n## Validation\n\n| check | result | detail |\n|---|---|---|\n")
    for c in checks:
        f.write(f"| {c[0]} | {c[1]} | {c[2]} |\n")
    f.write("\n## Vehicles\n\n" + tr.to_markdown(index=False) + "\n")
    f.write("\n![speed histogram](speed_hist.png)\n")

print(json.dumps(summary, ensure_ascii=False, default=str))
for c in checks:
    print(" | ".join(c))
print("report:", os.path.join(out_dir, "report.md"))
