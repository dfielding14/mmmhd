"""Audit the reference ladder and paired radial runs. Plot errors against actual work."""

import csv

import numpy as np

from movingmesh.analysis.compare_feedback import pair, response
from movingmesh.analysis.compare_superbubble import COLORS, LABELS
from movingmesh import superbubble as wind
from movingmesh.radial import Shells
from movingmesh.visualization.plotting import db, save
from movingmesh.benchmarks.radial_convergence import CHI, END, GAMMA, ROOT

BUDGET = 8.5e6


def profile(z):
    shell = Shells(z["points"])
    np.testing.assert_allclose(shell.volume, z["volume"], atol=0.0, rtol=1.0e-13)
    m, p, E = z["U"].T
    T = (GAMMA - 1) * (E / m - 0.5 * (p / m) ** 2)
    rho = m / shell.volume
    assert T.min() > 0 and rho.min() > 0
    return shell, T, rho


def interface(z):
    shell, T, rho = profile(z)
    r = shell.centroid[:, 0]
    p = z["U"][:, 1]

    def crossing(t):
        hot = np.flatnonzero(T > t)
        if not len(hot) or hot[-1] == len(T) - 1:
            return np.nan
        j = hot[-1]
        return r[j] + (r[j + 1] - r[j]) * np.log(T[j] / t) / np.log(T[j] / T[j + 1])

    inner, outer = crossing(100.0), crossing(5.0)
    hot = np.flatnonzero(T > 4.0)
    cooling_cells = np.nan
    if len(hot):
        i = hot[-1]
        tcool = T[i] / ((GAMMA - 1) * wind.COOLING * rho[i])
        cooling_cells = np.sqrt(CHI * tcool) / np.diff(shell.edges)[i]
    return dict(
        central_radius=shell.edges[1],
        source_cells=np.count_nonzero(wind.weights(shell)),
        shell_peak_r=r[rho.argmax()],
        peak_density=rho.max(),
        T_max=T.max(),
        R100=inner,
        R5=outer,
        width=outer - inner,
        band_cells=np.sum((r >= inner) & (r <= outer)),
        cooling_cells=cooling_cells,
        total_pr=p.sum(),
        ejecta_pr=(z["tag"] / z["U"][:, 0]) @ p,
    )


def write(name, rows):
    with (ROOT / name).open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0])
        out.writeheader()
        out.writerows(rows)


def sample(folder, scheme, digest, anchor, order=2, target=wind.T_STAR, source="standard"):
    row, _ = pair(folder, scheme, target, digest)
    data = folder if target == wind.T_STAR else folder / f"T{target:g}"
    with np.load(data / scheme / "driven/final.npz") as z:
        assert z["time"] == END and z["power"] == wind.POWER and z["gamma"] == GAMMA
        assert z["conductivity"] == "conductivity" and z["viscosity"] == 0.0
        assert z["source_mesh"] == source and z["ambient_time"] == 0.025 and z["remap_order"] == order
        np.testing.assert_allclose(z["e0"], z["m0"] / (GAMMA - 1), rtol=1.0e-14, atol=0.0)
        row = dict(order=order, source_mesh=source, inserted=int(z["inserted"]), **row, **interface(z))
    for key in ("ambient_pr", "retention"):
        row[key + "_error"] = row[key] / anchor[key] - 1.0
    return row


def equal_cap(rows, anchor):
    """Hold the hot-gas energy target fixed and vary the mass and tracer conditions."""
    trials = sorted((ROOT / "order2").glob("*/T1/*/driven/final.npz"))
    sizes = {int(path.parents[3].name) for path in trials}
    subset = [r for r in rows if r["n"] in sizes and r["order"] == 2]
    for path in trials:
        root, scheme = path.parents[3], path.parents[1].name
        digest = wind.initial_id(*wind.initial(int(root.name), radial=True))
        subset.append(sample(root, scheme, digest, anchor, target=1.0))
    root = ROOT / "order2" / "1024"
    with np.load(root / "T1/hybrid/driven/final.npz") as a, np.load(root / "thermal/driven/final.npz") as b:
        for key in ("points", "U", "tag", "pressure_work", "volume"):
            np.testing.assert_array_equal(a[key], b[key])
    subset.sort(key=lambda r: (r["n"], wind.SCHEMES.index(r["scheme"])))
    write("energy_cap.csv", subset)
    return [r for r in subset if r["scheme"] == "tracer" and r["T_star"] == 1.0]


def source_mesh(rows, anchor):
    root = ROOT / "order2/1024"
    digest = wind.initial_id(*wind.initial(1024, radial=True))
    subset = [r for r in rows if r["n"] == 1024 and r["order"] == 2]
    for mode in ("protect", "insert"):
        for scheme in wind.SCHEMES:
            subset.append(sample(root / mode, scheme, digest, anchor, source=mode))
    write("source_mesh.csv", subset)
    fig, axes = db.subplots(1, 3, figsize=(11.8, 4.1), layout="constrained")
    for j, (scheme, label, color) in enumerate(zip(wind.SCHEMES, LABELS, COLORS)):
        selected = [r for r in subset if r["scheme"] == scheme]
        assert [r["source_mesh"] for r in selected] == list(wind.SOURCE_MESHES)
        x = np.arange(3) + (j - 1.5) * 0.045
        for ax, key, factor in zip(
            axes, ("source_cells", "ambient_pr_error", "updates"), (1.0, 100.0, 1.0e-6)
        ):
            ax.plot(x, [factor * r[key] for r in selected], "o-", color=color, label=label, ms=5, lw=1.5)
    axes[0].set(yscale="log", yticks=[1, 2, 5, 10, 20, 50, 100], yticklabels=[1, 2, 5, 10, 20, 50, 100])
    db.reference_band(axes[1], -1, 1, color="#e0f3eb", alpha=1, zorder=-1)
    axes[2].set(yscale="log", yticks=[1, 2, 5, 10, 20], yticklabels=[1, 2, 5, 10, 20])
    for ax, title in zip(
        axes, ("Shells covering the source", "Ambient momentum error  (%)", "Cell updates  (millions)")
    ):
        ax.set(xlabel="Source mesh treatment", ylabel=title)
        ax.set_xticks(range(3), ["Standard", "Protect", "Insert"])
        ax.set_xlim(-0.26, 2.26)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=4, frameon=False)
    save(fig, ROOT / "source_mesh")


def collect():
    refs = []
    for path in ROOT.glob("reference*.npz"):
        with np.load(path) as z:
            assert z["power"] == wind.POWER and z["time"] == END and z["chi"] == CHI
            assert z["gamma"] == GAMMA and abs(z["residual"]) < 2.0e-11
            p = float(z["ambient_pr"])
            np.testing.assert_allclose(response(z, 0.3)[0], p, rtol=0.0, atol=1.0e-13)
            ref = dict(
                n=int(z["n"]),
                ambient_pr=p,
                ambient_pr_R04=response(z, 0.4)[0],
                retention=float(z["retained"]) / (END * wind.POWER),
                steps=int(z["steps"]),
                updates=int(z["n"]) * int(z["steps"]),
                residual=float(z["residual"]),
                wall_s=float(z["wall_s"]),
                **interface(z),
            )
            refs.append(ref)
    refs.sort(key=lambda a: a["n"])
    anchor = refs[-1]
    rows = []
    digests = {}
    for path in sorted(ROOT.glob("order*/*/*/driven/final.npz")):
        folder = path.parents[2]
        n, scheme = int(folder.name), path.parents[1].name
        order = int(folder.parent.name[-1])
        if n not in digests:
            digests[n] = wind.initial_id(*wind.initial(n, radial=True))
        row = sample(folder, scheme, digests[n], anchor, order)
        assert row["n"] == n
        rows.append(row)
    rows.sort(key=lambda a: (a["order"], wind.SCHEMES.index(a["scheme"]), a["n"]))
    for row in refs:
        for key in ("ambient_pr", "retention"):
            row[key + "_error"] = row[key] / anchor[key] - 1.0
    write("reference.csv", refs)
    write("summary.csv", rows)
    for row in refs[-2:]:
        print(
            "Reference",
            row["n"],
            "p",
            row["ambient_pr"],
            "retention",
            row["retention"],
            "cells across T = 100 to 5",
            row["band_cells"],
        )
    matched = []
    for scheme in wind.SCHEMES:
        runs = [a for a in rows if a["order"] == 2 and a["scheme"] == scheme]
        near = min(runs, key=lambda a: abs(a["updates"] - BUDGET))
        assert abs(near["updates"] / BUDGET - 1) < 0.02
        matched.append(near)
        stable = next(
            (r for k, r in enumerate(runs) if all(abs(a["ambient_pr_error"]) < 0.01 for a in runs[k:])),
            None,
        )
        print(
            f"{scheme:8s} {near['n']:5d}  {near['updates'] / 1e6:.2f} M  "
            f"p error {near['ambient_pr_error']:+.2%}  retention {near['retention']:.2%}  "
            f"within 1% from {stable['n'] if stable else 'unreached'}"
        )
    write("matched.csv", matched)
    tracer = equal_cap(rows, anchor)
    source_mesh(rows, anchor)
    return rows, anchor, matched, tracer


def draw(rows, ref, matched, tracer):
    fig, axes = db.subplots(2, 2, figsize=(11, 7.8), layout="constrained")
    ax, en, rim, zoom = axes.ravel()
    for scheme, color, label, near in zip(wind.SCHEMES, COLORS, LABELS, matched):
        data = [a for a in rows if a["scheme"] == scheme and a["order"] == 2]
        x = [a["updates"] / 1.0e6 for a in data]
        name = r"Tracer $T_\star=10$" if scheme == "tracer" else label
        ax.plot(x, [100 * abs(a["ambient_pr_error"]) for a in data], "o-", color=color, ms=4, label=name)
        en.plot(x, [100 * a["retention"] for a in data], "o-", color=color, ms=4)
        with np.load(ROOT / "order2" / str(near["n"]) / scheme / "driven" / "final.npz") as z:
            shell, T, _ = profile(z)
            for panel in (rim, zoom):
                panel.stairs(T, shell.edges, baseline=None, color=color, lw=1.6)
    for a, key in ((ax, "ambient_pr_error"), (en, "retention")):
        a.plot(
            [r["updates"] / 1.0e6 for r in tracer],
            [100 * abs(r[key]) for r in tracer],
            "^--",
            color=COLORS[-1],
            markerfacecolor="white",
            ms=5,
            label=r"Tracer $T_\star=1$",
        )
    with np.load(ROOT / f"reference{ref['n']}.npz") as z:
        shell, T, _ = profile(z)
        for panel in (rim, zoom):
            panel.plot(shell.centroid[:, 0], T, color="0.2", linestyle="--", lw=1.6)
    db.reference_band(ax, 0.005, 1.0, color="#e0f3eb", alpha=0.8, zorder=-3)
    ax.axhline(1.0, lw=1.0, color="#567267", ls="--")
    ax.set(xscale="log", yscale="log", ylim=(0.007, 50), ylabel="Absolute momentum error  (%)")
    en.axhline(100 * ref["retention"], lw=1.5, color="0.2", ls="--")
    en.set(xscale="log", ylabel="Retained fraction of injected energy  (%)")
    for a in (ax, en):
        a.set_xlabel("Cell updates in the wind run  (millions)")
        a.axvline(BUDGET / 1.0e6, color="#7d8692", ls=":", lw=1.0)
    db.reference_band(rim, 0, wind.RADIUS, axis="x", color="#f5e6d7", alpha=1, zorder=-3)
    rim.text(0.02, 2.2, "Wind", ha="center", color="#854e27", fontsize=9)
    rim.set(xlim=(0, 0.217), ylabel="Temperature", xlabel="Radius (matched cost)")
    zoom.set(xlim=(0.178, 0.199), ylabel="Temperature", xlabel="Radius (matched cost)")
    for a in (rim, zoom):
        a.set(yscale="log", ylim=(0.7, 1100))
    handles, labels = ax.get_legend_handles_labels()
    handles.append(zoom.lines[-1])
    labels.append(f"Fixed grid ({ref['n']:,})")
    fig.legend(
        handles, labels, loc="outside upper center", ncol=6, fontsize=9, frameon=False, columnspacing=1.3
    )
    save(fig, ROOT / "convergence")


if __name__ == "__main__":
    draw(*collect())
