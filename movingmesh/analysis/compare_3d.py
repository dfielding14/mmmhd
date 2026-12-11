"""Run or audit the four matched magnetized, multiphase wind experiments."""

import argparse
import csv
from pathlib import Path

import cmasher as cmr
import numpy as np
from cmcrameri import cm as cmc
from matplotlib.colors import LogNorm
from scipy.spatial import cKDTree
from scipy.stats import qmc

from movingmesh.analysis.compare import midplane
from movingmesh.analysis.compare_feedback import compare_pair, response
from movingmesh.analysis.compare_superbubble import COLORS, LABELS
from movingmesh import superbubble as wind
from movingmesh.adapt import measure
from movingmesh.visualization.plotting import db, map_label, save
from movingmesh.benchmarks.validate_3d import audit

RADII = np.array([0.25, 0.30, 0.35, 0.40])


def volume_samples(z):
    """Integrate piecewise-constant momentum and energy on common points in a ball."""
    tree = cKDTree(z["points"], boxsize=1.0)
    U, V = z["mhd_U"], z["volume"]
    ambient = (1.0 - z["tag"] / U[:, 0]) / V
    momentum = ambient[:, None] * U[:, 1:4]
    energy = U[:, 4] / V
    result = []
    R = RADII[-1]
    for seed in range(9176, 9180):
        u, v, w = qmc.Sobol(3, scramble=True, seed=seed).random_base2(18).T
        radius, phi, mu = R * np.cbrt(u), 2 * np.pi * v, 2 * w - 1
        s = np.sqrt(1 - mu**2)
        direction = np.column_stack((s * np.cos(phi), s * np.sin(phi), mu))
        cell = tree.query(0.5 + radius[:, None] * direction)[1]
        dp = np.einsum("ij,ij->i", momentum[cell], direction)
        band = np.searchsorted(RADII, radius)
        dv = (4 * np.pi / 3) * R**3 / len(u)
        np.testing.assert_allclose(
            dv * np.bincount(band).cumsum(), 4 * np.pi / 3 * RADII**3, atol=dv, rtol=0.0
        )
        result.append([dv * np.bincount(band, weights=x).cumsum() for x in (dp, energy[cell])])
    return np.asarray(result)


def crossover(data):
    """Set the hybrid energy cap to the initial mean thermal energy per cell."""
    gas = data["U"]
    return float((data["gamma"] - 1) * measure(gas, "thermal").mean() / gas[:, 0].mean())


def run(folder, scheme, scale=1.0, equal_cap=False, sync=False):
    with np.load(folder / "initial.npz") as z:
        assert z["points"].shape[1] == 3 and z["remap_order"] == 2
        n = int(z["n"])
        t_star = crossover(z) if equal_cap else wind.T_STAR
        audit(z)
    for control in (True,) if sync else (False, True):
        wind.run(
            scheme,
            n=n,
            control=control,
            ism=folder / "initial.npz",
            source_mesh="insert",
            remap_order=2,
            parallel_conductivity=1.0e-4,
            viscosity=1.0e-4,
            target_scale=scale,
            t_star=t_star,
            match_clock=sync,
        )


def temperature(z):
    gas = z["U"]
    return (z["gamma"] - 1) * measure(gas, "thermal") / gas[:, 0]


def select(folder, budget):
    """Select runs using only completed work counts, never their physical outcome."""
    if budget is None:
        return [folder / "insert"] * len(wind.SCHEMES)
    selected = []
    for scheme in wind.SCHEMES:
        trials = []
        for root in (folder / "insert", *sorted(folder.glob("scale*/insert"))):
            if all((root / scheme / kind / "final.npz").is_file() for kind in ("driven", "control")):
                h = np.genfromtxt(root / scheme / "driven" / "history.csv", delimiter=",", names=True)
                updates = h["updates"][-1]
                trials.append((abs(updates / budget - 1.0), root))
                print(scheme, root.parent.name, int(updates))
        if not trials or min(trials)[0] > 0.05:
            raise ValueError(f"{scheme} has no completed pair within 5% of {budget} updates")
        selected.append(min(trials)[1])
    return selected


def collect(folder, roots, output, equal_cap=False, sync=False):
    with np.load(folder / "initial.npz") as z:
        grid, U = wind.ism_state(z)
        digest = wind.initial_id(grid, U)
        initial = U.sum(axis=0)
        cap = crossover(z)
        audit(z)
        T, m, V = temperature(z), z["U"][:, 0], z["volume"]
        print(
            f"Initial mass fractions T < 0.5: {m[T < 0.5].sum() / m.sum():.4f}, "
            f"T > 2: {m[T > 2].sum() / m.sum():.4f}, cavity volume: {V[T > 10].sum():.6g}"
        )
        assert np.all(T[wind.weights(grid.mesh) > 0] > 10.0)
    rows, histories = [], []
    for scheme, root in zip(wind.SCHEMES, roots):
        target = cap if equal_cap and scheme in ("hybrid", "tracer") else wind.T_STAR
        control = "synchronized" if sync else "control"
        row, history = compare_pair(root, root, scheme, target, digest, control)
        row["data_dir"] = str(root.relative_to(folder))
        row["control"] = control
        row["peak_relative_divB"] = row["peak_divB"] = row["independent"] = 0.0
        changes = ("insert_dK", "insert_dB", "adapt_dK", "adapt_dB")
        row.update(dict.fromkeys(changes, 0.0))
        ps, samples = [], []
        for kind in ("driven", control):
            path = root / scheme / kind
            h = np.genfromtxt(path / "history.csv", delimiter=",", names=True)
            np.testing.assert_allclose(
                [h[k][0] for k in ("mass", "px", "py", "pz", "energy", "tag")],
                initial,
                rtol=0.0,
                atol=1.0e-12,
            )
            row["peak_relative_divB"] = max(row["peak_relative_divB"], max(h["divB_relative"]))
            row["peak_divB"] = max(row["peak_divB"], max(h["divB_max"]))
            for key in changes:
                row[key] += h[key][-1] if kind == "driven" else -h[key][-1]
            with np.load(path / "final.npz") as z:
                assert z["remap_order"] == 2 and z["source_mesh"] == "insert"
                assert z["parallel_conductivity"] == z["viscosity"] == 1.0e-4 and z["conductivity"] == 0.0
                assert z["time"] == 0.05 and z["power"] == (wind.POWER if kind == "driven" else 0.0)
                np.testing.assert_array_equal(z["mean_field"], grid.mean)
                row["independent"] = max(row["independent"], audit(z))
                T = temperature(z)
                gas = z["U"]
                assert np.all(gas[:, 0] > 0) and np.all(T > 0)
                kinetic = 0.5 * ((gas[:, 1:4] ** 2).sum(1) / gas[:, 0]).sum()
                magnetic = 0.5 * z["volume"] @ (z["B"] ** 2).sum(1)
                np.testing.assert_allclose(
                    [gas[:, 4].sum() - kinetic, magnetic],
                    [h["thermal"][-1], h["magnetic"][-1]],
                    rtol=0.0,
                    atol=1.0e-12,
                )
                ps.append([response(z, r)[0] for r in RADII])
                samples.append(volume_samples(z))
                if kind == "driven":
                    row.update(
                        target_scale=float(z.get("target_scale", 1.0)),
                        initial_cells=len(U),
                        parallel_conductivity=float(z["parallel_conductivity"]),
                        splits=int(h["splits"][-1]),
                        merges=int(h["merges"][-1]),
                        inserted=int(h["inserted"][-1]),
                        retries=int(h["retries"][-1]),
                        hot_volume=z["volume"][T > 10].sum(),
                        hot_cells=int((T > 10).sum()),
                        mean_source_neff=np.diff(h["time"]) @ h["source_neff"][:-1] / h["time"][-1],
                    )
                else:
                    row.update(control_steps=int(h["step"][-1]), control_updates=int(h["updates"][-1]))
        p25, p30, p35, p40 = np.subtract(*ps)
        np.testing.assert_allclose([p30, p40], [row["ambient_pr"], row["ambient_pr_R04"]], atol=1.0e-14)
        row.update(ambient_pr_R025=p25, ambient_pr_R035=p35)
        paired = np.subtract(*samples)
        for r, p, error, energy in zip(
            RADII,
            paired[:, 0].mean(0),
            paired[:, 0].std(0, ddof=1) / np.sqrt(len(paired)),
            paired[:, 1].mean(0),
        ):
            suffix = f"_R{round(100 * r):03d}"
            row["volume_pr" + suffix] = p
            row["quadrature_se" + suffix] = error
            row["retention" + suffix] = energy / row["injected"]
        rows.append(row)
        histories.append(history)
        print(
            f"{scheme:8s}  retained {row['retention']:.3%}  p_r {p30:.7f}  "
            f"{row['updates']:,} updates  peak imbalance {row['peak_relative_divB']:.2e}"
        )
    with (output / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return rows, histories


def draw(folder, rows, histories):
    fig, (en, p, cost) = db.subplots(1, 3, figsize=(12, 4.1), layout="constrained")
    for row, (t, pr, _, _, energy), label, color in zip(rows, histories, LABELS, COLORS):
        en.plot(t[1:], 100 * energy[1:] / (t[1:] * wind.POWER), color=color, label=label)
        p.plot(t, pr, color=color)
        cost.scatter(row["updates"] / 1.0e6, pr[-1], s=65, color=color)
        cost.plot([row["updates"] / 1.0e6] * 2, [pr[-1], row["ambient_pr_R04"]], color=color)
        cost.scatter(row["updates"] / 1.0e6, row["ambient_pr_R04"], s=54, facecolor="none", edgecolor=color)
    for ax, title in zip(
        (en, p, cost), ("Energy retained  (%)", "Signed ambient momentum", "Momentum at fixed time")
    ):
        ax.set(xlabel="Time", ylabel=title)
    cost.set_xlabel("Wind cell updates  (millions)")
    cost.margins(x=0.14, y=0.18)
    fig.legend(*en.get_legend_handles_labels(), ncol=4, loc="outside upper center", frameon=False)
    clock = "synchronized" if rows[0]["control"] == "synchronized" else "independent"
    fig.supxlabel(
        f"Wind and control use {clock} adaptation times.  Filled points use radius 0.30 and open points use 0.40.",
        fontsize=9,
    )
    save(fig, folder / "comparison")


def slices(folder, roots):
    fig, axes = db.subplots(3, 4, figsize=(12, 8.6), layout="constrained")
    fields = [
        (LogNorm(0.003, 10.0), db.cmap("density"), "Density"),
        (LogNorm(0.25, 1000.0), cmr.ember, "Temperature"),
        (LogNorm(0.025, 2.0), cmc.batlow, "Field strength"),
    ]
    for j, (scheme, label, root) in enumerate(zip(wind.SCHEMES, LABELS, roots)):
        with np.load(root / scheme / "driven" / "final.npz") as z:
            k = midplane(z["points"], 0.15, 0.85, 560)
            data = [z["U"][:, 0] / z["volume"], temperature(z), np.linalg.norm(z["B"], axis=1)]
            for a, values, (norm, cmap, _) in zip(axes[:, j], data, fields):
                a.imshow(
                    values[k],
                    origin="lower",
                    extent=(0.15, 0.85, 0.15, 0.85),
                    cmap=cmap,
                    norm=norm,
                    interpolation="nearest",
                )
                db.naked(a, fill_canvas=False)
            map_label(axes[0, j], label)
    for row, (_, _, label) in zip(axes, fields):
        db.shared_colorbar([ax.images[0] for ax in row], layout_axes=row, pad=0.012, extend="both", label=label)
    fig.supxlabel(
        "Midplane at z = 0.5    ·    Each panel spans 0.70 box lengths    ·    t = 0.05", fontsize=10
    )
    save(fig, folder / "slices")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--run", nargs="+", choices=wind.SCHEMES)
    parser.add_argument("--target-scale", type=float, default=1.0)
    parser.add_argument(
        "--sync-controls",
        action="store_true",
        help="synchronize control mesh changes to the saved wind times, subcycling the fluid if needed",
    )
    parser.add_argument(
        "--equal-cap", action="store_true", help="match the hybrid and tracer caps to the thermal target"
    )
    parser.add_argument(
        "--budget", type=int, help="select completed pairs within 5%% of this many wind cell updates"
    )
    args = parser.parse_args()
    if args.equal_cap and (args.budget or args.target_scale != 1.0):
        parser.error("Use the equal-cap comparison at the default normalization")
    if args.budget is not None and (args.budget <= 0 or args.run):
        parser.error("--budget requires a positive work count and completed runs")
    if args.run:
        if args.equal_cap and not set(args.run) <= {"hybrid", "tracer"}:
            parser.error("--equal-cap applies to hybrid and tracer only")
        for scheme in args.run:
            run(args.folder, scheme, args.target_scale, args.equal_cap, args.sync_controls)
    else:
        if args.target_scale != 1.0:
            parser.error("--target-scale sets the normalization for --run")
        roots = select(args.folder, args.budget)
        output = args.folder / f"budget{args.budget}" if args.budget else args.folder
        if args.equal_cap:
            with np.load(args.folder / "initial.npz") as z:
                mixed = args.folder / f"T{crossover(z):g}" / "insert"
            roots = [mixed if s in ("hybrid", "tracer") else root for s, root in zip(wind.SCHEMES, roots)]
            output = args.folder / "equal_cap"
        if args.sync_controls:
            output = output / "synchronized"
        output.mkdir(parents=True, exist_ok=True)
        draw(output, *collect(args.folder, roots, output, args.equal_cap, args.sync_controls))
        slices(output, roots)
