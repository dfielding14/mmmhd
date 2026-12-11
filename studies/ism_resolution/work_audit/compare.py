"""Use the paired replays and saved snapshots to show the dependence on the chosen interface."""
import csv
import json
from pathlib import Path
import dbfplot as db
import matplotlib.pyplot as plt
import numpy as np

root = Path("output/ism_resolution/work_audit")
schemes = ("mass", "thermal")
powers = {}
with (root / "endpoints.csv").open() as f:
    for row in csv.DictReader(f):
        if row["n"] == "192":
            powers[row["scheme"]] = row
budget = []
for scheme in schemes:
    driven, control = (json.loads((root / f"{scheme}_{kind}.json").read_text()) for kind in ("driven", "control"))
    delta = {key: driven[key] - control[key] for key in driven}
    assert abs(delta["initial_ambient"]) < 1e-13
    terms = ("direct_wind", "thermal_sources", "W_f", "hydro_other", "remap")
    assert abs(delta["final_ambient"] - sum(delta[k] for k in terms)) < 1e-12
    budget.append(dict(scheme=scheme, ambient_delta_E=delta["final_ambient"],
                       **{key: delta[key] for key in terms + ("W_capped_f", "W_T10", "W_T30", "W_T100")},
                       source_f_mean=delta["wind_weighted_f_mid"]/.5, residual=delta["closure"]))
with (root/"budget96.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=budget[0].keys())
    writer.writeheader()
    writer.writerows(budget)

db.use()
fig, axes = db.subplots(1, 2, figsize=(10.6, 4.2), sharey=True, layout="constrained")
names = ("f", "capped_f", "T10", "T30", "T100")
labels = [r"Ejecta fraction $f$", r"$\min(f/0.1,1)$", r"$T>10$", r"$T>30$", r"$T>100$"]
for i, (scheme, color) in enumerate(zip(schemes, db.colors("dark2", 3)[1:])):
    values = ([100*budget[i]["W_"+k]/.5 for k in names],
              [100*float(powers[scheme]["power_"+k])/10 for k in names])
    for ax, data in zip(axes, values):
        bars = ax.barh(np.arange(len(names)) + (i-.5)*.34, data, height=.285, label=scheme.title(), color=color)
        ax.bar_label(bars, fmt="%.1f", fontsize=9, padding=4)
for ax, xlabel in zip(axes, ("Integrated work / injected energy (%) at 96²",
                            "Final power / wind luminosity (%) at 192²")):
    ax.set(yticks=np.arange(len(names)), yticklabels=labels, xlim=(0,57), xlabel=xlabel)
axes[0].set_ylabel("Interface definition")
axes[0].invert_yaxis()
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", frameon=False, ncol=2)
db.savefig(fig, root / "interface_check", strict=True, ignore=("figure.size",))
plt.close(fig)
