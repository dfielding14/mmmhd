"""Quantify the effects of preparing or retaining the evolved 3D ISM mesh."""

import csv
from pathlib import Path

import numpy as np
from cmcrameri import cm as cmc
from matplotlib.colors import LogNorm
from matplotlib.patches import Circle

from movingmesh.analysis.compare import midplane
from movingmesh.analysis.compare_3d import RADII, temperature
from movingmesh.analysis.compare_superbubble import COLORS, LABELS
from movingmesh.superbubble import CAVITY, SCHEMES
from movingmesh.visualization.plotting import db, map_label, save

ROOT = Path("output/mhd3d")
SETUPS = ("native16", "native24", "run16", "run24")
NAMES = ("Evolved 16³", "Evolved 24³", "Remap to 16³", "Remap to 24³")


def initial_states():
    fig, axes = db.subplots(
        1, 5, figsize=(15.6, 3.65), width_ratios=[1, 1, 1, 1, 1.4], layout="constrained"
    )
    dist = axes[-1]
    rows = []
    with np.load(ROOT / "run16/box/final.npz") as original:
        for ax, setup, name, color in zip(axes, SETUPS, NAMES, db.colors("dark2", 4)):
            parent_file = ROOT / ("native24" if setup == "native24" else "run16") / "box/final.npz"
            with np.load(ROOT / setup / "initial.npz") as z, np.load(parent_file) as parent:
                assert Path(str(z["snapshot"])).resolve() == parent_file.resolve()
                for key in (
                    "seed",
                    "drive",
                    "correlation",
                    "cooling_time",
                    "time",
                    "mean_field",
                    "criterion",
                    "viscosity",
                    "parallel_conductivity",
                    "remap_order",
                ):
                    np.testing.assert_array_equal(original[key], parent[key])
                np.testing.assert_array_equal(z["mean_field"], parent["mean_field"])
                if setup.startswith("native"):
                    exterior = np.linalg.norm(parent["centroid"] - 0.5, axis=1) >= CAVITY
                    np.testing.assert_array_equal(parent["points"], z["points"])
                    np.testing.assert_array_equal(parent["mhd_U"][exterior], z["mhd_U"][exterior])
                T, m, V = temperature(z), z["U"][:, 0], z["volume"]
                cold = m[T < 0.5].sum() / m.sum()
                cavity = V[T > 10.0].sum()
                # Conservation bounds how much cold mass clearing the cavity could remove.
                original_mass = parent["U"][:, 0]
                original_cold = original_mass[temperature(parent) < 0.5].sum()
                cleared = original_mass.sum() - m[T <= 10.0].sum()
                if setup.startswith("native"):
                    np.testing.assert_allclose(cleared, original_mass[~exterior].sum(), atol=1.0e-13)
                rows.append(
                    dict(
                        setup=setup,
                        cells=len(m),
                        mass=m.sum(),
                        parent_cold_mass=original_cold,
                        cleared_mass=cleared,
                        cold_mass=m[T < 0.5].sum(),
                        cold_fraction=cold,
                        warm_fraction=m[(T > 2.0) & (T < 10.0)].sum() / m.sum(),
                        intermediate_fraction=m[(T >= 0.5) & (T <= 2.0)].sum() / m.sum(),
                        effective_radius=np.cbrt(0.75 * cavity / np.pi),
                        cavity_volume=cavity,
                    )
                )
                k = midplane(z["points"])
                cmap = cmc.vik
                ax.imshow(
                    T[k],
                    norm=LogNorm(0.25, 4.0),
                    cmap=cmap,
                    interpolation="nearest",
                    origin="lower",
                    extent=(0, 1, 0, 1),
                )
                ax.add_patch(Circle((0.5, 0.5), CAVITY, fill=False, color="white", lw=1.1))
                db.naked(ax, fill_canvas=False)
                map_label(ax, name)
                map_label(ax, f"{cold:.1%} cold mass", loc="lower left")
                outside = T < 10.0
                bins = np.arange(-0.675, 0.68, 0.05)
                d, _ = np.histogram(np.log10(T[outside]), bins, weights=m[outside] / m.sum())
                np.testing.assert_allclose(d.sum(), m[outside].sum() / m.sum(), atol=1.0e-13)
                dist.stairs(d / np.diff(bins), 10**bins, color=color, lw=1.7, label=name)
    bar = db.shared_colorbar(
        [ax.images[0] for ax in axes[:-1]], layout_axes=axes[:-1], orientation="horizontal", aspect=58, pad=0.015
    )
    bar.set_ticks([0.25, 0.5, 1, 2, 4], labels=["0.25", "0.5", "1", "2", "4"])
    db.suppress_minor_labels(bar.ax, axis="x")
    bar.set_label("Midplane temperature   ·   white circle marks the launch cavity", fontsize=9)
    dist.set(xscale="log", xlabel="Temperature", ylabel="Mass fraction per dex")
    dist.set_xticks([0.25, 0.5, 1, 2, 4], ["0.25", "0.5", "1", "2", "4"])
    dist.minorticks_off()
    dist.legend(frameon=False, fontsize=9)
    save(fig, ROOT / "preparation")
    with (ROOT / "preparation.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def responses():
    folders = ["native16", "run24", "native16/budget1400000", "native16/equal_cap"]
    names = [NAMES[0], NAMES[3], "Matched work", "Equal energy cap"]
    results = []
    for folder in folders:
        with (ROOT / folder / "synchronized/summary.csv").open() as f:
            data = list(csv.DictReader(f))
        assert [row["scheme"] for row in data] == list(SCHEMES)
        assert all(r["control"] == "synchronized" for r in data)
        results.append(data)
    fig, axes = db.subplots(1, 3, figsize=(12.1, 5.45), layout="constrained", sharey=True)
    for i, (label, color) in enumerate(zip(LABELS, COLORS)):
        y = np.arange(len(folders)) + 0.16 * (i - 1.5)
        for ax, (k, unit) in zip(
            axes, [("retention", 100.0), ("volume_pr_R030", 1.0), ("updates", 1.0e-6)]
        ):
            x = [float(data[i][k]) * unit for data in results]
            if k == "volume_pr_R030":
                for a, data in zip(y, results):
                    radii = [
                        float(data[i][key])
                        for key in ("volume_pr_R025", "volume_pr_R030", "volume_pr_R035", "volume_pr_R040")
                    ]
                    ax.hlines(a, min(radii), max(radii), lw=2.0, color=color, alpha=0.5)
            ax.scatter(x, y, s=41, color=color, label=label, zorder=3, edgecolor="white", lw=0.5)
    axes[0].set_ylabel("Initial state or comparison")
    axes[0].invert_yaxis()
    axes[0].set_yticks(np.arange(len(names)), names)
    for ax, title in zip(
        axes, ("Energy retained  (%)", "Ambient radial momentum", "Wind cell updates  (millions)")
    ):
        ax.set_xlabel(title)
        for j in range(1, len(names)):
            ax.axhline(j - 0.5, color="#e5e7e9", lw=0.7)
        ax.margins(x=0.1, y=0.09)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", frameon=False, ncol=4)
    fig.supxlabel(
        "Momentum is integrated to radius 0.30. Lines span apertures from 0.25 to 0.40.  "
        "Matched work and the equal cap use the evolved 16³ mesh.",
        fontsize=9,
    )
    save(fig, ROOT / "refinement")


def control_clocks():
    root = ROOT / "native16"
    fig, (free, sync, aperture) = db.subplots(1, 3, figsize=(12.5, 4.2), layout="constrained")
    rows = []
    with (root / "synchronized/summary.csv").open() as f:
        data = list(csv.DictReader(f))
    for row, label, color in zip(data, LABELS, COLORS):
        folder = root / "insert" / row["scheme"]
        h = np.genfromtxt(folder / "driven/history.csv", delimiter=",", names=True)
        t = h["time"]
        for ax, mode in [(free, "control"), (sync, "synchronized")]:
            c = np.genfromtxt(folder / mode / "history.csv", delimiter=",", names=True)
            if mode == "synchronized":
                np.testing.assert_array_equal(c["time"][np.searchsorted(c["time"], t)], t)
            d = {
                k: h[k] - np.interp(t, c["time"], c[k])
                for k in ("energy", "radiated", "heating", "ambient_pr")
            }
            np.testing.assert_allclose(
                d["energy"] + d["radiated"] - d["heating"], h["injected"], atol=1.0e-12, rtol=0.0
            )
            ax.plot(t[1:], 100 * d["energy"][1:] / h["injected"][1:], color=color, label=label)
            for time in (0.006, t[-1]):
                delta = {k: np.interp(time, t, h[k]) - np.interp(time, c["time"], c[k]) for k in d}
                i = np.searchsorted(t, time, side="right") - 1
                j = np.searchsorted(c["time"], time, side="right") - 1
                delta["merges"] = int(h["merges"][i] - c["merges"][j])
                eta = delta["energy"] / np.interp(time, t, h["injected"])
                rows.append(dict(scheme=row["scheme"], control=mode, time=time, retention=eta, **delta))
        assert abs(eta - float(row["retention"])) < 1.0e-12
        p = [float(row[f"volume_pr_R{round(r * 100):03d}"]) for r in RADII]
        aperture.plot(RADII, p, "o-", ms=4, color=color)
    lo, hi = np.array([free.get_ylim(), sync.get_ylim()]).T
    for ax in (free, sync):
        ax.set(xlabel="Time", ylabel="Energy retained  (%)", ylim=(lo.min(), hi.max()))
        ax.axhline(100, ls="--", color="0.5", lw=1.0)
    aperture.set(xlabel="Aperture radius", ylabel="Signed ambient momentum", xticks=RADII)
    free.set_xlabel("Time (independent adaptation)")
    sync.set_xlabel("Time (synchronized adaptation)")
    aperture.set_ylabel(r"Signed ambient momentum at $t=0.05$")
    fig.legend(*free.get_legend_handles_labels(), loc="outside upper center", ncol=4, frameon=False)
    fig.supxlabel(
        "The wind is identical in both panels on the left. Only the timing of the no-wind control changes.",
        fontsize=9,
    )
    save(fig, ROOT / "controls")
    with (ROOT / "controls.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    initial_states()
    responses()
    control_clocks()
