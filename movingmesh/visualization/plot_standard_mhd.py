"""Audit the standard MHD suite and compare the saved solutions with their references."""

import csv

import cmasher as cmr
import numpy as np
from cmcrameri import cm as cmc
from scipy.spatial import cKDTree
from scipy.stats import qmc

from movingmesh.benchmarks import validate_3d as spatial
from movingmesh.benchmarks import validate_mhd as planar
from movingmesh import mhd
from movingmesh.mesh import build
from movingmesh.visualization.plotting import db, map_label, save
from movingmesh.benchmarks.standard_mhd import (
    AXIS,
    B0,
    RADIUS,
    ROOT,
    SPATIAL,
    loop_radius,
    rj_solution,
    tube_states,
)

PLANAR = ROOT / "planar"
TUBES = ROOT / "tubes"
QUANTITIES = ("rho", "vx", "vy", "vz", "p", "Bx", "By", "Bz")
TEAL, RUST, PURPLE, PINK = db.colors("dark2", 4)
INK = "0.2"


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (ROOT / f"{name}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def reference(case, x):
    """Primitives at physical distance x from the initial interface."""
    if case == "rj2a":
        q, speeds = rj_solution()
        return q[np.searchsorted(tube_states(case)[2] * speeds, x)]
    with np.load(PLANAR / "reference_16384.npz") as z:
        q = np.zeros((len(x), 8))
        q[:, 5] = 0.75
        for column, truth in zip([0, 1, 2, 4, 6], z["q"]):
            q[:, column] = np.interp(x + 0.5, z["x"], truth)
        return q


def tube(case, path):
    _, gamma, time, length = tube_states(case)
    with np.load(path) as z:
        assert np.isclose(2 * length * z["time"], time) and z["gamma"] == gamma
        pos = z["centroid"][:, 0] % 1
        i = np.flatnonzero(pos >= 0.5)
        x = 2 * length * (pos[i] - 0.75)
        q, weight = z["q"][i], z["volume"][i]
    err = np.average(abs(q - reference(case, x)), axis=0, weights=weight)
    return x, q, dict(zip(QUANTITIES, err))


def audit_row(folder, source, group):
    """Recompute the discrete constraint from the saved incidence data."""
    case, n = source["case"], int(source["n"])
    planar_case = group == "planar"
    with np.load(folder / f"{case}_{n}.npz") as z:
        h, q, v = z["history"], z["q"], z["volume"]
        check = planar.audit(z)[1] if planar_case else spatial.audit(z)
        assert np.isfinite(h).all() and np.all(np.diff(h[:, 0]) > 0)
        assert h[0, 0] == 0 and h[-1, 0] == float(source["time"]) == z["time"]
        assert len(h) - 1 == int(source["steps"])
        assert h[:, 4].min() > 0 and q[:, 0].min() > 0
        assert np.isfinite(q).all() and (v > 0).all()
        if not planar_case:
            assert h[:, 6].min() > 0
            np.testing.assert_array_equal(q[:, 5:], z["B"])
            # Verify the generator potential as well as the independent
            # edge-to-face sum. A missing scale can change a restarted curl.
            f = mhd.restore_field(build(z["points"], z["box"]), z)
            np.testing.assert_allclose(f.B, z["B"], rtol=1.0e-11, atol=2.0e-13)
            np.testing.assert_allclose(f.flux, z["face_flux"], rtol=1.0e-11, atol=2.0e-14)
        U = z["mhd_U"]
        kinetic = 0.5 * (U[:, 1:4] ** 2).sum(1) / U[:, 0]
        magnetic = 0.5 * v * (q[:, 5:] ** 2).sum(1)
        pressure = (z["gamma"] - 1) * (U[:, 4] - kinetic - magnetic) / v
        np.testing.assert_allclose(q[:, 4], pressure, rtol=1.0e-12, atol=1.0e-13)
        np.testing.assert_allclose(q[:, 0], U[:, 0] / v, rtol=1.0e-13)
        peak, conservation = h[:, 2].max(), h[:, 3].max() / v.sum()
        assert peak <= 64 * spatial.EPS and conservation < 1.0e-11
        assert peak == float(source["peak_rel_divB" if planar_case else "peak_relative"])
        return dict(
            group=group,
            case=case,
            n=n,
            cells=len(q),
            steps=len(h) - 1,
            retries=int(source["retries"]),
            fallbacks=int(source["fallbacks"]),
            min_pressure=h[:, 4].min(),
            peak_divB=h[:, 1].max(),
            peak_relative=peak,
            independent=check,
            conservation_per_volume=conservation,
        )


def audits():
    results = []
    for table in ("benchmarks", "fine"):
        for row in read(PLANAR / f"{table}.csv"):
            results.append(audit_row(PLANAR, row, "planar"))
    # The face counter must leave the independently run 48² blast unchanged.
    blasts = PLANAR / "blasts"
    with np.load(PLANAR / "blast_48.npz") as z, np.load(blasts / "blast_48.npz") as repeat:
        for key in z.files:
            np.testing.assert_array_equal(repeat[key], z[key])
    for row in read(blasts / "blasts.csv"):
        assert 0 <= int(row["affected_steps"]) <= int(row["fallbacks"])
        assert 0 <= int(row["local_faces"]) <= int(row["total_faces"])
        if int(row["n"]) != 48:
            results.append(audit_row(blasts, row, "planar"))
    for folder, cases, group in (
        (spatial.ROOT, ("fast", "alfven", *spatial.OBLIQUE, "blast"), "cube"),
        (SPATIAL, ("rotor", "vortex", "loop"), "cube"),
        (TUBES, ("brio", "rj2a"), "tube"),
        (ROOT / "stretched", ("brio", "rj2a"), "stretched"),
    ):
        for case in cases:
            for row in read(folder / f"{case}.csv"):
                results.append(audit_row(folder, row, group))
    sweep = ROOT / "stretched" / "sweep"
    for table in sorted(sweep.glob("summary_*.csv")):
        rows = read(table)
        assert len(rows) == 80 and {(int(r["seed"]), float(r["jitter"])) for r in rows} == {
            (s, j) for j in (0.05, 0.10, 0.15, 0.20) for s in range(20)
        }
        for row in rows:
            results.append(audit_row(sweep, row, "sweep"))
    assert any(r["group"] == "sweep" for r in results)
    write("audit", results)
    return results


def wave_errors():
    results = []
    for case in spatial.OBLIQUE:
        rows = read(spatial.ROOT / f"{case}.csv")
        for row in rows:
            n = int(row["n"])
            field, U, period = spatial.initial(case, n)
            q0 = mhd.primitive(field, U, spatial.GAMMA)
            start = spatial.mode_coefficient(case, field.mesh.centroid, q0, field.mesh.volume)
            with np.load(spatial.ROOT / f"{case}_{n}.npz") as z:
                x, q, v = z["centroid"], z["q"], z["volume"]
                final = spatial.mode_coefficient(case, x, q, v)
                error = float(row["error"])
                assert error == z["history"][-1, 5] and z["time"] == period
                exact = spatial.oblique_mode(case, x, period)[0]
                np.testing.assert_allclose(error, np.max(v @ abs(q - exact)) / 1.0e-5, rtol=1.0e-12)
                results.append(
                    dict(
                        case=case,
                        n=n,
                        error=error,
                        amplitude=abs(final),
                        phase_deg=np.angle(final, deg=True),
                        initial_amplitude=abs(start),
                        propagated_fraction=abs(final / start),
                        phase_drift_deg=np.angle(final / start, deg=True),
                    )
                )
        assert float(rows[-1]["error"]) < float(rows[0]["error"])
    write("waves", results)
    return results


def shock_errors():
    # A narrow reference plateau can sit entirely between two layers of
    # centroids. Integrate the actual Voronoi cells on common volume samples.
    sample = qmc.Sobol(3, scramble=True, seed=913).random_base2(19)
    sample[:, 0] = 0.5 + 0.5 * sample[:, 0]
    results = []
    for folder in (TUBES, ROOT / "stretched"):
        for case in ("brio", "rj2a"):
            rows = read(folder / f"{case}.csv")
            length = tube_states(case)[3]
            truth = reference(case, 2 * length * (sample[:, 0] - 0.75))
            for row in rows:
                n = int(row["n"])
                path = folder / f"{case}_{n}.npz"
                _, q, centroid = tube(case, path)
                with np.load(path) as z:
                    tree = cKDTree(z["points"], boxsize=z["box"])
                    cell = tree.query(sample * z["box"])[1]
                    diff = abs(z["q"][cell] - truth)
                error = diff.mean(0)
                results.append(
                    dict(
                        mesh=folder.name,
                        case=case,
                        n=n,
                        **dict(zip(QUANTITIES, error)),
                        vy_min=q[:, 2].min(),
                        vy_max=q[:, 2].max(),
                        quadrature_change=max(abs(error - diff[: len(diff) // 2].mean(0))),
                        **{f"centroid_{k}": v for k, v in centroid.items()},
                    )
                )
    for case in ("brio", "rj2a"):
        subset = [r for r in results if r["mesh"] == "tubes" and r["case"] == case]
        assert all(subset[-1][key] < subset[0][key] for key in ("rho", "p", "By"))
    write("shocks", results)
    return results


def loop_cell_mean(m, order):
    """Integrate the analytic curl over each polyhedron via its surface."""
    # Integral(curl A) = integral(n x A). Only the scalar coefficient of
    # the prescribed axial potential needs quadrature on each flat face.
    f, e = m.face, m.edge
    c = (m.points[m.i] + 0.5 * m.distance[:, None] * m.normal + m.offset)[f]
    a = m.vertex[m.start[e]] + m.box * m.lift - c
    d = m.edge_vector[e]
    # Distance to the nearest loop axis is 1-Lipschitz.
    near = loop_radius(c) < RADIUS + np.maximum(np.linalg.norm(a, axis=1), np.linalg.norm(a + d, axis=1))
    f, c, a, d = f[near], c[near], a[near], d[near]
    area2 = np.linalg.norm(np.cross(a, d), axis=1)
    nodes, w = np.polynomial.legendre.leggauss(order)
    nodes, w = (nodes + 1) / 2, w / 2
    integral = np.zeros_like(area2)
    for u, wu in zip(nodes, w):
        for v, wv in zip(nodes, w):
            r = loop_radius(c + u * (a + v * d))
            integral += u * wu * wv * np.maximum(RADIUS - r, 0.0)
    face = B0 * np.bincount(f, area2 * integral, minlength=len(m.i))
    vector = face[:, None] * np.cross(m.normal, AXIS)
    field = np.zeros_like(m.points)
    np.add.at(field, m.i, vector)
    np.add.at(field, m.j, -vector)
    return field / m.volume[:, None]


def loop_errors():
    from movingmesh.benchmarks.standard_mhd import initial

    energy = 0.5 * B0**2 * np.pi * RADIUS**2 * np.sqrt(2)

    def axial(v, b):
        return np.sqrt((v @ (b @ AXIS) ** 2) / (v @ np.sum(b * b, axis=1)))

    def projection(mesh, b):
        def power(field):
            return 0.5 * mesh.volume @ (field**2).sum(1)

        exact = loop_cell_mean(mesh, 10)
        projected = power(exact)
        delta = abs(power(loop_cell_mean(mesh, 6)) - projected) / energy
        assert 0 < projected < energy and delta < 1.0e-3
        return projected / energy, np.sqrt(power(b - exact) / projected), delta

    rows = []
    for r in read(SPATIAL / "loop.csv"):
        n = int(r["n"])
        field, _, _, _ = initial("loop", n)
        proj0, err0, delta0 = projection(field.mesh, field.B)
        with np.load(SPATIAL / f"loop_{n}.npz") as z:
            h, b, v = z["history"], z["B"], z["volume"]
            e0, e1 = h[[0, -1], 7]
            np.testing.assert_allclose(
                e0, 0.5 * field.mesh.volume @ np.sum(field.B**2, axis=1), rtol=1.0e-12
            )
            np.testing.assert_allclose(e1, 0.5 * v @ np.sum(b * b, axis=1), rtol=1.0e-12)
            proj1, err1, delta1 = projection(build(z["points"]), b)
            rows.append(
                dict(
                    n=n,
                    initial_over_exact=e0 / energy,
                    final_over_exact=e1 / energy,
                    retained=e1 / e0,
                    axial_initial=axial(field.mesh.volume, field.B),
                    axial_final=axial(v, b),
                    projection_initial=proj0,
                    projection_final=proj1,
                    relative_L2_initial=err0,
                    relative_L2_final=err1,
                    quadrature_change=max(delta0, delta1),
                )
            )
    write("field_loop", rows)
    return rows


def extrusions():
    """Compare piecewise-constant 3D and 2D solutions at the same volume samples."""
    xyz = qmc.Sobol(d=3, scramble=True, seed=417).random_base2(19)
    rows = []
    for case in ("rotor", "vortex"):
        with np.load(PLANAR / f"{case}_192.npz") as z:
            reference_q = z["q"][cKDTree(z["points"], boxsize=1).query(xyz[:, :2])[1]]
            time = z["time"]
        levels = [int(r["n"]) for r in read(SPATIAL / f"{case}.csv")]
        for dim, folder, sizes in ((2, PLANAR, levels + [96]), (3, SPATIAL, levels)):
            for n in sizes:
                with np.load(folder / f"{case}_{n}.npz") as z:
                    assert z["time"] == time
                    q, v = z["q"], z["volume"]
                    mapped = q[cKDTree(z["points"], boxsize=1).query(xyz[:, :dim])[1]]
                    key = [0, 4]
                    err = abs(mapped[:, key] - reference_q[:, key]).mean(0) / reference_q[:, key].mean(0)
                    vz = (v @ (q[:, 0] * q[:, 3] ** 2)) / (v @ (q[:, 0] * np.sum(q[:, 1:4] ** 2, axis=1)))
                    bz = (v @ q[:, 7] ** 2) / (v @ np.sum(q[:, 5:] ** 2, axis=1))
                    rows.append(
                        dict(
                            case=case,
                            dim=dim,
                            n=n,
                            rho_L1_rel=err[0],
                            p_L1_rel=err[1],
                            kinetic_z_fraction=vz,
                            magnetic_z_fraction=bz,
                        )
                    )
    write("extrusions", rows)
    return rows


def extrusion_errors(rows):
    fig, axes = db.subplots(1, 2, figsize=(9.6, 4.15), layout="constrained")
    for ax, case, label in zip(axes, ("rotor", "vortex"), ("Rotor", "Orszag–Tang")):
        for dim, color in ((2, PURPLE), (3, TEAL)):
            group = [r for r in rows if r["case"] == case and r["dim"] == dim]
            n = [r["n"] for r in group]
            for key, symbol, style in (("rho_L1_rel", r"$\rho$", "o-"), ("p_L1_rel", "$P$", "s--")):
                ax.plot(
                    n, [100 * r[key] for r in group], style, color=color, ms=4, label=f"{dim}D {symbol}"
                )
        ticks = n + [96]
        ax.set(
            xscale="log",
            xlabel=r"Initial cells per side $N$",
            ylabel=rf"{label} relative $L^1$ error (%)",
            ylim=(0, None),
        )
        ax.set_xticks(ticks, list(map(str, ticks)))
        db.suppress_minor_labels(ax, axis="x")
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=4, loc="outside upper center", frameon=False)
    save(fig, ROOT / "extrusion_errors")


def convergence(waves, shocks, audit):
    fig, (a, b, c) = db.subplots(1, 3, figsize=(13, 4.15), layout="constrained")
    for case, label, color, marker in (
        ("linear_fast", "Fast", PURPLE, "o"),
        ("linear_alfven", "Alfvén", TEAL, "s"),
        ("slow", "Slow", RUST, "^"),
        ("entropy", "Entropy", PINK, "D"),
    ):
        rows = [r for r in waves if r["case"] == case]
        a.loglog(
            [r["n"] for r in rows],
            [r["error"] for r in rows],
            marker=marker,
            ms=4,
            color=color,
            label=label,
        )
    levels = sorted({r["n"] for r in waves})
    guide, _ = db.powerlaw(a, -2, anchor=(8, 0.12), xlim=(8, levels[-1]), color=INK, lw=1.2)
    guide.set_label(r"$N^{-2}$")
    a.set(xlabel="Cells per side", ylabel=r"Largest measured $L^1$ / wave amplitude")
    a.set_xticks(levels, list(map(str, levels)))
    a.legend(frameon=False, loc="lower left", fontsize=8.5, ncol=2, columnspacing=0.9)
    for case, label, color in (("brio", "Brio–Wu", PURPLE), ("rj2a", "Ryu–Jones", RUST)):
        rows = [r for r in shocks if r["case"] == case and r["mesh"] == "tubes"]
        for col, ls, symbol in (("rho", "-", r"$\rho$"), ("By", "--", r"$B_y$")):
            x = [r["n"] // 2 for r in rows]
            b.loglog(
                x, [r[col] for r in rows], ls=ls, marker="o", ms=4, color=color, label=f"{label}  {symbol}"
            )
    b.set(xlabel="Initial cells along the scored half-box", ylabel="Mean absolute error")
    sizes = sorted({r["n"] // 2 for r in shocks if r["mesh"] == "tubes"})
    b.set_xticks(sizes, list(map(str, sizes)))
    for ax in (a, b):
        db.suppress_minor_labels(ax, axis="x")
        low, high = ax.get_ylim()
        ticks = [m * 10.0**e for e in range(-4, 1) for m in (1, 2, 5) if low <= m * 10.0**e <= high]
        db.format_axis(ax.yaxis, "decimal", ticks=ticks)
        db.suppress_minor_labels(ax, axis="y")
    b.legend(frameon=False, fontsize=8.5, loc="lower left")
    groups = [
        ("planar", "2D suite"),
        ("cube", "3D cubes"),
        ("tube", "3D tubes"),
        ("stretched", "4:1 tubes"),
        ("sweep", "4:1 sweep"),
    ]
    peak = [max(r["peak_relative"] for r in audit if r["group"] == key) / spatial.EPS for key, _ in groups]
    c.barh([label for _, label in groups], peak, color=[PURPLE, TEAL, TEAL, RUST, RUST], height=0.55)
    c.bar_label(c.containers[0], fmt="%.2f", padding=5, fontsize=9)
    c.axvline(1, lw=1, color=INK, ls="--")
    c.set(
        ylabel="Test family",
        xlabel=r"Peak relative imbalance / $\epsilon_{64}$",
        xlim=(0, 1.23 * max(peak)),
    )
    c.invert_yaxis()
    save(fig, ROOT / "convergence")


def shock_profiles(shocks):
    fig, axes = db.subplots(3, 2, figsize=(11, 8.7), sharex="col", layout="constrained")
    for j, (case, name, columns) in enumerate(
        (
            ("brio", "Brio–Wu", [(0, r"$\rho$"), (6, r"$B_y$"), (2, r"$v_y$")]),
            ("rj2a", "Ryu–Jones 2a", [(0, r"$\rho$"), (7, r"$B_z$"), (2, r"$v_y$")]),
        )
    ):
        _, _, time, length = tube_states(case)
        rows = [r for r in shocks if r["case"] == case and r["mesh"] == "tubes"]
        lo, hi = -length / 2, length / 2
        for row, color, ms, alpha in ((rows[1], RUST, 8, 0.45), (rows[-1], TEAL, 4, 0.35)):
            n = row["n"]
            x, q, _ = tube(case, TUBES / f"{case}_{n}.npz")
            for a, (col, _) in zip(axes[:, j], columns):
                a.scatter(
                    x,
                    q[:, col],
                    color=color,
                    s=ms,
                    alpha=alpha,
                    lw=0,
                    rasterized=True,
                    label=rf"${n}\times4\times4$",
                )
        for i, (a, (col, label)) in enumerate(zip(axes[:, j], columns)):
            if case == "brio":
                with np.load(PLANAR / "reference_16384.npz") as z:
                    x = z["x"] - 0.5
                a.plot(x, reference(case, x)[:, col], color=INK, lw=1.3, label="16,384-cell HLL")
            else:
                plateaus, speeds = rj_solution()
                a.stairs(
                    plateaus[:, col],
                    np.r_[lo, time * speeds, hi],
                    baseline=None,
                    lw=1.3,
                    color=INK,
                    label="Seven-wave solution",
                )
            a.set(ylabel=label, xlim=(lo, hi))
        axes[0, j].legend(
            loc="upper center",
            fontsize=8,
            ncol=3,
            markerscale=2.3,
            frameon=False,
            columnspacing=1.0,
            handletextpad=0.4,
        )
        axes[0, j].margins(y=0.24)
        axes[2, j].set_xlabel(rf"{name} distance from initial jump   ($t={time:g}$)")
    save(fig, ROOT / "shock_tubes")


def plane(z, extent=(0, 1), size=660):
    low, high = extent
    x = low + (high - low) * (np.arange(size) + 0.5) / size
    points = z["points"]
    xy = list(np.meshgrid(x, x))
    if points.shape[1] == 3:
        xy.append(np.full((size, size), 0.5))
    i = cKDTree(points, boxsize=1.0).query(np.stack(xy, axis=-1))[1]
    return z["q"][i]


def nonlinear():
    # Shared normalizations facilitate a direct comparison for the two
    # extruded problems. The blasts differ in geometry and strength.
    fig, axes = db.subplots(2, 3, figsize=(11.9, 8.1), layout="constrained")
    for j, (case, name, cmap, label) in enumerate(
        (
            ("rotor", "Rotor", cmr.ember, r"Magnetic pressure $B^2/2$"),
            ("vortex", "Orszag–Tang", db.cmap("density"), r"Density $\rho$"),
            ("blast", "Magnetized blast", db.cmap("density"), r"Density $\rho$"),
        )
    ):
        folder = spatial.ROOT if case == "blast" else SPATIAL
        planar_folder = PLANAR / "blasts" if case == "blast" else PLANAR
        levels = (192, int(read(folder / f"{case}.csv")[-1]["n"]))
        extent = (0.18, 0.82) if case == "rotor" else (0, 1)
        values = []
        for root, n in zip((planar_folder, folder), levels):
            with np.load(root / f"{case}_{n}.npz") as z:
                q = plane(z, extent)
                values.append(0.5 * (q[:, :, 5:] ** 2).sum(2) if case == "rotor" else q[:, :, 0])
        vmax = max(np.percentile(f, 99.95) for f in values)
        for i, (ax, f, n) in enumerate(zip(axes[:, j], values, levels)):
            ax.imshow(
                f,
                origin="lower",
                extent=(*extent, *extent),
                interpolation="nearest",
                vmin=0,
                vmax=vmax,
                cmap=cmap,
            )
            db.naked(ax, fill_canvas=False)
            title = f"{name}    ${n}^{i + 2}$"
            if case == "blast":
                title += ("    $t=0.02$", "    $t=0.05$")[i]
            map_label(ax, title)
        db.shared_colorbar(
            [ax.images[0] for ax in axes[:, j]],
            layout_axes=axes[:, j],
            location="bottom",
            pad=0.025,
            aspect=28,
            label=label,
            extend="max",
        )
    save(fig, ROOT / "nonlinear")


def field_loop(rows):
    n = rows[-1]["n"]
    fig, ((a, b), (c, d)) = db.subplots(2, 2, figsize=(10.4, 8.2), layout="constrained")
    with np.load(SPATIAL / f"loop_{n}.npz") as z:
        field = plane(z)[:, :, 5:] / B0
    theta = np.linspace(0, 2 * np.pi, 400)
    axial = field @ AXIS
    limit = np.max(abs(axial))
    for ax, title, col, vmin, vmax, cmap in (
        (a, "Field strength", np.linalg.norm(field, axis=2), 0, 1.1, cmr.ember),
        (b, "Spurious axial component", axial, -limit, limit, cmc.vik),
    ):
        im = ax.imshow(
            col,
            extent=(0, 1, 0, 1),
            origin="lower",
            interpolation="nearest",
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
        )
        ax.plot(
            0.5 + RADIUS * np.sqrt(2) * np.cos(theta),
            0.5 + RADIUS * np.sin(theta),
            lw=1.0,
            ls="--",
            color="white" if ax is a else INK,
        )
        ax.set(xticks=[0, 0.5, 1], yticks=[0, 0.5, 1], xlabel="x", ylabel="y")
        map_label(ax, rf"{title}   ${n}^3$")
        db.colorbar(im, layout_axes=ax, pad=0.025, label=r"$|B|/B_0$" if ax is a else r"$B_\parallel/B_0$")
    levels = [r["n"] for r in rows]
    colors = db.discrete_line_colors(levels, "rainforest", start=0.12, stop=0.75)
    for row, color in zip(rows, colors):
        with np.load(SPATIAL / f"loop_{row['n']}.npz") as z:
            h = z["history"]
            c.plot(h[:, 0], 100 * h[:, 7] / h[0, 7], color=color, label=rf"${row['n']}^3$")
    c.set(xlabel=r"Box traversals in $x$", ylabel=r"$E_B / E_B(0)$  (%)")
    c.legend(ncol=2, fontsize=9, loc="lower left")
    for key, label, marker in (
        ("projection_initial", "Analytic cell means", "o"),
        ("initial_over_exact", "Initial CT field", "s"),
        ("final_over_exact", "CT after one crossing", "^"),
    ):
        d.plot(levels, [100 * r[key] for r in rows], marker=marker, label=label)
    d.set(
        xlabel=r"Initial cells per side $N$", ylabel=r"$E_B / E_{B,\mathrm{continuum}}$  (%)", xticks=levels
    )
    d.legend(fontsize=9)
    save(fig, ROOT / "field_loop")


if __name__ == "__main__":
    from movingmesh.visualization.plot_mhd import draw

    draw(PLANAR)
    audit = audits()
    waves = wave_errors()
    shocks = shock_errors()
    loops = loop_errors()
    extrusion_errors(extrusions())
    convergence(waves, shocks, audit)
    shock_profiles(shocks)
    nonlinear()
    field_loop(loops)
