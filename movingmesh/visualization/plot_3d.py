"""Recheck stored 3D wave and blast snapshots, then plot convergence and flux closure."""

import numpy as np

from movingmesh.visualization.plotting import db, save
from movingmesh.benchmarks.validate_3d import EPS, ROOT, audit


def read(case):
    table = np.genfromtxt(ROOT / f"{case}.csv", delimiter=",", names=True, ndmin=1)
    assert np.all(np.diff(table["n"]) > 0)
    if case in ("fast", "alfven", "blast"):
        for row in table:
            with np.load(ROOT / f"{case}_{int(row['n'])}.npz") as z:
                h = z["history"]
                assert len(h) == row["steps"] + 1 and np.all(np.diff(h[:, 0]) > 0) and h[:, 4].min() > 0
                assert np.isfinite(h).all() and h[:, 2].max() < 64 * EPS and h[:, 3].max() < 1.0e-11
                measured = [h[-1, 0], h[:, 1].max(), h[:, 2].max(), h[:, 3].max(), h[-1, 5], audit(z)]
                keys = ("time", "peak_divB", "peak_relative", "conservation", "error", "independent")
                np.testing.assert_allclose(measured, [row[k] for k in keys], rtol=1.0e-12, atol=0.0)
    return table


def draw():
    fig, (wave, heat, flux) = db.subplots(1, 3, figsize=(12.2, 3.9), layout="constrained")
    teal, rust, purple, pink = db.colors("dark2", 4)
    for case, label, color in [
        ("acoustic", "Sound", rust),
        ("fast", "Fast", teal),
        ("alfven", "Alfvén", purple),
        ("blast", "Blast", pink),
    ]:
        table = read(case)
        n = table["n"]
        if case != "blast":
            err = table["error"]
            order = np.log(err[-2] / err[-1]) / np.log(n[-1] / n[-2])
            print(f"{label}    n={n[-1]:.0f}    error={err[-1]:.6g}    last order={order:.3f}")
            wave.plot(n, err, "o-", color=color, label=label, ms=4.5)
        if case != "acoustic":
            flux.plot(n, table["peak_relative"] / EPS, "o-", color=color, label=label, ms=4.5)
    table = read("conduction")
    for key, ref, label, color in [
        ("along", 1.0, "Along", teal),
        ("oblique", 0.5, "45°", purple),
        ("across", 0.0, "Across", rust),
    ]:
        heat.plot(table["n"], abs(table[key] - ref), "o-", ms=4.5, color=color, label=label)
    wave.set(xscale="log", yscale="log", ylim=(0.012, None), ylabel="One-period error / initial amplitude")
    guide, _ = db.powerlaw(wave, -2, anchor=(10, 0.095), xlim=(10, 24), lw=1.2, color="0.25")
    guide.set_label(r"$N^{-2}$")
    heat.set(yscale="log", ylabel="Conduction rate error / parallel rate")
    flux.set(ylabel=r"Peak relative flux imbalance / $\epsilon_{64}$", ylim=(0, None))
    flux.axhline(1.0, color="0.25", lw=1.0, ls="--")
    for a in (wave, heat, flux):
        a.set(xscale="log", xlabel="Initial cells per side")
        ticks = [4, 6, 8, 12, 16, 24] if a is not heat else [6, 8, 12, 16, 24]
        if a is flux and a.dataLim.xmax >= 32:
            ticks.append(32)
        a.set_xticks(ticks, list(map(str, ticks)))
        db.suppress_minor_labels(a, axis="x")
        a.legend(fontsize=9)
    save(fig, ROOT / "validation")


if __name__ == "__main__":
    draw()
