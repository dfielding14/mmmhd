"""Locate the initial acoustic pulse in the R-z cooling flows and measure its strength.

Sample the actual Voronoi states. All perturbations compare a cell to the
analytic initial condition at that cell's current volume centroid. The energy
fluxes are local linear acoustic diagnostics, separate from the exact budget.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from matplotlib.colors import SymLogNorm
from scipy.integrate import cumulative_trapezoid, trapezoid
from scipy.spatial import cKDTree

from movingmesh.analysis.compare_rotating_flow import check
from movingmesh.cgm import Flow, GAMMA, TCIRC, TVIR
from movingmesh.visualization.plotting import db, save

ROOT = Path("output/flow_box")
RADII = np.array([2., 3., 4., 6., 8., 10., 12., 15., 20., 25., 30., 40., 50., 60., 70., 80., 90., 95.])
# The first short trials predate the saved ic field. They used the same
# analytic profiles as the named modes to double precision.
CONTROLS = {"coarse": "legacy", "baseline": "legacy", "finer_halo": "legacy",
            "smooth32": "smooth", "smooth": "smooth", "slow32": "rotating", "slow": "rotating",
            "mass15": "legacy", "mass3": "legacy"}


def write_table(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def acceleration(flow, ic, radii, nmu=48, delta=1.e-5):
    """RMS meridional Eulerian acceleration in units of g for CORE < r < OUTER."""
    mu, weights = np.polynomial.legendre.leggauss(nmu)
    x = (radii[:, None, None]*np.column_stack((np.sqrt(1-mu**2), mu))).reshape(-1, 2)
    r = np.linalg.norm(x, axis=1)
    q = flow.initial(x, ic)
    a = -x/r[:, None]**2
    a[:, 0] += q[:, 2]**2/x[:, 0]
    for j in range(2):
        dx = r[:, None]*delta*np.eye(2)[j]
        dq = (flow.initial(x+dx, ic)-flow.initial(x-dx, ic))/(2*delta*r[:, None])
        a -= q[:, [1+2*j]]*dq[:, [1, 3]]
        a[:, j] -= dq[:, 4]/q[:, 0]
    return np.sqrt(((a*a).sum(axis=1)*r**2).reshape(len(radii), nmu) @ (.5*weights))


def shell_series(folder, radii, nmu=256, stride=1, limit=None, ic=None, spin=1.):
    """Solid-angle averages, polar and equatorial sectors, and linear acoustic powers."""
    with np.load(folder/"initial.npz") as z:
        sonic = float(z["sonic"])
        flow = Flow(sonic)
        ic = ic or str(z.get("ic", "legacy"))
        initial = flow.initial(z["centroid"], ic)
        initial[:, 2] *= spin
        np.testing.assert_allclose(initial, z["q"], rtol=1.e-11, atol=2.e-13)
    mu = 2*(np.arange(nmu)+.5)/nmu-1
    sine = np.sqrt(1-mu**2)
    rays = np.column_stack((sine, mu))
    x = radii[:, None, None]*rays
    shape = x.shape[:2]
    qref = flow.initial(x.reshape(-1, 2), ic).reshape(*shape, 5)
    vref = (qref[:, :, [1, 3]]*rays).sum(axis=2)
    cref = np.sqrt(GAMMA*qref[:, :, 4]/qref[:, :, 0])
    area = 4*np.pi*radii**2/flow.mdot
    impedance_plus = qref[:, :, 0]*np.maximum(0., cref+vref)
    impedance_minus = qref[:, :, 0]*(cref-vref)
    polar, equator = abs(mu) > .75, abs(mu) < .25
    result = {}
    paths = sorted((folder.parent/"movies"/"frames"/folder.name).glob("*.npz"))
    for path in paths[:limit:stride]:
        with np.load(path) as z:
            t, q, c = float(z["time"]), z["q"], z["centroid"]
            cells = cKDTree(z["points"]).query(x)[1]
        used, index = np.unique(cells, return_inverse=True)
        index = index.reshape(shape)
        c, q = c[used], q[used]
        ref = flow.initial(c, ic)
        dv = ((q-ref)[:, [1, 3]]*c).sum(axis=1)/np.linalg.norm(c, axis=1)
        dp = (q[:, 4]-ref[:, 4])/np.sqrt(GAMMA*ref[:, 0]*ref[:, 4])
        logrho = np.log(q[:, 0]/ref[:, 0])
        logp = np.log(q[:, 4]/ref[:, 4])
        plus = (.5*(dv+dp))[index]
        minus = (.5*(dv-dp))[index]
        flux = -q[index, 0]*(sine*q[index, 1]+mu*q[index, 3])
        row = dict(time=t, vr=dv[index].mean(1), dp=dp[index].mean(1),
                   rho=logrho[index].mean(1), p=logp[index].mean(1),
                   entropy=(logp-GAMMA*logrho)[index].mean(1), mdot=area*flux.mean(1),
                   plus=plus.mean(1), minus=minus.mean(1),
                   quad=(2.5*(3*mu**2-1)*plus).mean(1),
                   polar=plus[:, polar].mean(1), equator=plus[:, equator].mean(1),
                   polar_mdot=area*flux[:, polar].mean(1), equator_mdot=area*flux[:, equator].mean(1),
                   power_out=area*(impedance_plus*plus**2).mean(1),
                   power_in=area*(impedance_minus*minus**2).mean(1))
        for key, value in row.items():
            result.setdefault(key, []).append(value)
    result = {key: np.asarray(values) for key, values in result.items()}
    expected = np.atleast_1d(np.genfromtxt(folder/"history.csv", delimiter=",", names=True))
    np.testing.assert_array_equal(result["time"], expected["time"][:limit:stride])
    np.testing.assert_allclose(result["vr"][0], 0., atol=2.e-13)
    np.testing.assert_allclose(result["plus"][0], 0., atol=2.e-13)
    return dict(r=radii, sonic=sonic, nmu=nmu, ic=ic, **result)


def window(t, y, left, right):
    """Interpolate just the endpoints so every comparison uses the same interval."""
    keep = (t > left) & (t < right)
    times = np.r_[left, t[keep], right]
    return times, np.interp(times, t, y)


def pulse_metrics(data, name, radii=RADII):
    """Use one fixed arrival window for each shell, retaining angular power before averaging."""
    t = data["time"]
    rows = []
    for radius in radii:
        # The spreading pulse reaches the short-window edges in the outer
        # halo. Widen there, and omit windows not yet observed in full.
        extra = max(0., radius-20)/8
        left, right = max(0., radius-4-extra), radius+5+extra
        if right > t[-1]:
            continue
        j = np.flatnonzero(data["r"] == radius)[0]

        def series(key):
            return window(t, data[key][:, j], left, right)[1]

        sample, plus = window(t, data["plus"][:, j], left, right)
        rows.append(dict(run=name, r=radius, t0=left, t1=right,
                         peak=plus.max(), trough=plus.min(), t_peak=sample[plus.argmax()],
                         t_trough=sample[plus.argmin()], inward=abs(series("minus")).max(),
                         polar=abs(series("polar")).max(), equator=abs(series("equator")).max(),
                         quadrupole=abs(series("quad")).max(), entropy=abs(series("entropy")).max(),
                         energy_plus=trapezoid(series("power_out"), sample),
                         energy_minus=trapezoid(series("power_in"), sample)))
    return rows


def characteristics(flow, r):
    """Spherical acoustic travel times from r=1 and from the outer boundary."""
    _, u, T = flow.spherical(r)
    c = np.sqrt(GAMMA*T)
    outward = np.full_like(r, np.nan)
    if (c > u).all():
        outward = cumulative_trapezoid(1/(c-u), r, initial=0.)
    inward = cumulative_trapezoid(-1/(c+u)[::-1], r[::-1], initial=0.)[::-1]
    return outward, inward


def ic_check(out):
    r = np.unique(np.r_[np.geomspace(.08, 98., 350), .3, .5, .8, 1.1, 1.5, 2., 3., 4., 8., 10.])
    r = r[abs(r-1) > 1.e-4]
    fig, axes = db.subplots(1, 2, figsize=(7.7, 3.4), layout="constrained", sharey=True)
    rows = []
    for ax, sonic in zip(axes, (.1, 10.)):
        flow = Flow(sonic)
        residuals = {}
        for ic, name, color, ls in (("legacy", "Original", "C0", "-"),
                                    ("smooth", "Taper only", "C2", ":"),
                                    ("rotating", "Coupled", "C1", "-")):
            y = acceleration(flow, ic, r)
            residuals[ic] = y
            ax.plot(r, y, color=color, ls=ls, label=name)
        rows.extend(dict(sonic=sonic, r=x, **{k: v[j] for k, v in residuals.items()})
                    for j, x in enumerate(r))
        ax.axvline(1., ls="--", color=".55", lw=.8)
        ax.set(xscale="log", yscale="log", xlim=(.08, 60.), ylim=(1.e-5, 8.),
               xlabel=r"$r/R_{\rm circ}$")
        db.context(ax, rf"$R_{{\rm sonic}}/R_{{\rm circ}}={sonic:g}$", loc="upper right")
    axes[0].set_ylabel(r"Initial imbalance  $\langle|\partial_t {\bf v}_m|^2\rangle^{1/2}/g$")
    axes[0].legend(loc="lower left")
    save(fig, out/"initial_balance")
    write_table(out/"initial_balance.csv", rows)


def initial_profiles(out):
    """Show the actual angular variation of each start, before discretization."""
    fig, axes = db.subplots(2, 4, figsize=(11.6, 5.3), layout="constrained", sharex=True)
    r = np.geomspace(.08, 30., 1200)
    for i, sonic in enumerate((.1, 10.)):
        flow = Flow(sonic)
        for j, (ic, angle, label, color, ls) in enumerate((
                ("legacy", 90., "Original, equator", ".4", "-"),
                ("legacy", 30., r"Original, $\theta=30^\circ$", ".4", "--"),
                ("rotating", 90., "Coupled, equator", "C1", "-"),
                ("rotating", 30., r"Coupled, $\theta=30^\circ$", "C2", "--"))):
            theta = np.deg2rad(angle)
            x = r[:, None]*np.array([np.sin(theta), np.cos(theta)])
            q = flow.initial(x, ic)
            if j == 0:
                base = q[:, 0]
            vr = (x*q[:, [1, 3]]).sum(1)/r
            for k, v in enumerate((q[:, 0]/base, q[:, 4]/q[:, 0]/TVIR, -vr, x[:, 0]*q[:, 2])):
                if j != 1 or k == 3:
                    axes[i, k].plot(r, v, color=color, ls=ls, label=label)
        for k, ax in enumerate(axes[i]):
            ax.axvline(1., ls=":", lw=.8, color=".5")
            ax.set(xscale="log", xlim=(r[0], r[-1]))
            if i:
                ax.set_xlabel(r"$r/R_{\rm circ}$")
            if k == 3:
                ax.set_ylim(0., 1.1)
        axes[i, 0].set_ylabel(rf"$R_{{\rm sonic}}/R_{{\rm circ}}={sonic:g}$"+"\n"+r"$\rho/\rho_{\rm orig}$")
        axes[i, 1].set_ylabel(r"$T/T_{\rm vir}$")
        axes[i, 2].set_ylabel(r"$-v_r/v_c$")
        axes[i, 3].set_ylabel(r"$j_z/(R_{\rm circ}v_c)$")
    axes[1, 1].set_yscale("log")
    axes[1, 0].legend(*axes[1, 3].get_legend_handles_labels(), loc="upper right", fontsize=7.4)
    save(fig, out/"initial_profiles")


def controls(root, out):
    rows = []
    for name, mode in CONTROLS.items():
        case = next((root/"tests"/name).glob("n*/rs0.1"))
        data = shell_series(case, RADII[:6], ic=mode)
        rows.extend(pulse_metrics(data, name, RADII[:6]))
        np.savez_compressed(out/f"pulse_{name}.npz", **data)
    write_table(out/"pulse_controls.csv", rows)


def spin_control(root, out):
    """Vary only the initial rotation and the distant rotation supply."""
    fig, axes = db.subplots(1, 2, figsize=(7.9, 3.5), layout="constrained")
    rows = []
    for spin in (0., .5, .75, 1.):
        path = root/"tests"/f"spin_{spin:g}"/"n64_cap768"/"rs0.1"
        data = shell_series(path, np.array([2., 3.]), spin=spin)
        t = data["time"]
        plus = data["plus"][:, 0]
        axes[0].plot(t/TCIRC, plus, label=rf"$f_\phi={spin:g}$")
        slope = np.interp(.2, t, data["vr"][:, 0])/.2
        rows.append(dict(spin=spin, t_end=t[-1], a_r=slope, analytic=spin**2/12,
                         peak=plus.max(), trough=plus.min(),
                         peak_time=t[plus.argmax()], peak3=data["plus"][:, 1].max()))
    axes[0].set(xlim=(0., .30), xlabel=r"$t/t_{\rm circ}$",
                ylabel=r"Outgoing signal $A_+(r=2)/v_c$")
    axes[0].legend(loc="upper left", fontsize=8)
    axes[1].plot([0., 1.], [0., 1/12], color=".5", ls="--", label=r"$f_\phi^2/12$")
    axes[1].scatter([v["spin"]**2 for v in rows], [v["a_r"] for v in rows],
                    color="C0", label=r"Measured over $\Delta t=0.2t_0$")
    axes[1].set(xlabel=r"Squared rotation fraction $f_\phi^2$",
                ylabel=r"$\langle\Delta v_r(2)\rangle/\Delta t$  $[v_c/t_0]$")
    axes[1].legend(loc="upper left", fontsize=7.5)
    save(fig, out/"spin_control")
    write_table(out/"spin_control.csv", rows)


def record(root, out, name, sonic):
    folder = next((root/name).glob(f"n*/rs{sonic:g}"))
    with np.load(folder/"final.npz") as z:
        assert z["time"] >= 100.
    r = np.unique(np.r_[np.arange(1., 100., .5), 99.9, RADII])
    data = shell_series(folder, r, stride=2)
    np.savez_compressed(out/f"waves_{name}_rs{sonic:g}.npz", **data)
    if sonic < 1:
        write_table(out/f"pulse_{name}.csv", pulse_metrics(data, name))
    print(name, sonic, len(data["time"]), "samples", flush=True)


def control_figure(out):
    """Diagnostic at one radius, followed by the dependence on radius and the mesh."""
    fig, axes = db.subplots(2, 2, figsize=(8.7, 6.1), layout="constrained")
    a, b, c, d = axes.ravel()
    runs = {}
    for name in CONTROLS:
        with np.load(out/f"pulse_{name}.npz") as z:
            runs[name] = dict(z)
    original = runs["baseline"]
    j = np.flatnonzero(original["r"] == 8.)[0]
    t = original["time"]/TCIRC
    a.plot(t, original["vr"][:, j], label=r"$\delta v_r$")
    a.plot(t, original["dp"][:, j], ls="--", label=r"$\delta P/(\rho_i c_i)$")
    a.plot(t, original["minus"][:, j], color="C2", label=r"$A_-$")
    a.set_ylabel(r"Amplitude at $r=8$ $[v_c]$")
    for k, (name, label) in enumerate((("baseline", "Original"), ("slow", "Coupled"))):
        data = runs[name]
        for key, tag, ls in (("equator", "equator", "-"), ("polar", "poles", "--")):
            b.plot(data["time"]/TCIRC, data[key][:, j], color=f"C{k}",
                   ls=ls, label=f"{label}, {tag}")
    b.set_ylabel(r"Sector mean $A_+(8)/v_c$")
    for name, label, color in (("baseline", "Original", "C0"), ("smooth", "Taper only", "C2"),
                               ("slow", "Coupled", "C1")):
        data = runs[name]
        c.plot(data["time"]/TCIRC, data["plus"][:, j], color=color, label=label)
    c.set_ylabel(r"Shell mean $A_+(8)/v_c$")
    for ax in (a, b, c):
        ax.axhline(0., color=".6", ls=":", lw=.8)
        ax.set(xlim=(.4, 2.5), xlabel=r"$t/t_{\rm circ}$")
        ax.legend(loc="upper right", fontsize=7.6)
    for name, label, color, ls, marker in (
            ("coarse", r"Original $32,384$", "C0", ":", "o"),
            ("baseline", r"Original $64,768$", "C0", "-", "o"),
            ("finer_halo", r"Original $64,1536$", "C3", "--", "o"),
            ("smooth", r"Taper $64,768$", "C2", "-", "^"),
            ("slow", r"Coupled $64,768$", "C1", "-", "s")):
        rows = pulse_metrics(runs[name], name, np.array([4., 6., 8., 10.]))
        d.plot([v["r"] for v in rows], [v["energy_plus"] for v in rows],
               color=color, ls=ls, marker=marker, ms=3, label=label)
    d.set(xlabel=r"$r/R_{\rm circ}$", ylabel=r"$E_+/(\dot M_0 t_0 v_c^2)$",
          xticks=[4, 6, 8, 10], xlim=(3.8, 10.2), ylim=(0., .55))
    d.legend(loc="upper right", ncol=2, fontsize=7.1, columnspacing=.8, handlelength=1.4)
    save(fig, out/"pulse_controls")


def launch_figure(root, out):
    """Compare the opening wave on the same 128-sample-per-orbit cadence."""
    entries = [
        ("Original, mass", [(32, "tests/coarse"), (64, "tests/baseline"), (128, "original")]),
        ("Coupled, mass", [(64, "mass64"), (128, "rotating"), (256, "fine")]),
        (r"Coupled, $\beta=1/16$", [(64, "mix0625_64"), (128, "mix0625"), (256, "mix0625_fine")]),
        (r"Coupled, $\beta=1/4$", [(64, "mix25_64"), (128, "mix25")])]
    fig, (left, right) = db.subplots(1, 2, figsize=(8.9, 3.6), layout="constrained")
    rows = []
    for k, (label, cases) in enumerate(entries):
        energy = []
        for n, name in cases:
            folder = root/name/f"n{n}_cap{12*n}"/"rs0.1"
            data = shell_series(folder, RADII[:6], limit=321)
            metrics = pulse_metrics(data, name, RADII[:6])
            assert len(data["time"]) == 321 and len(metrics) == 6
            rows.extend(dict(n=n, **row) for row in metrics)
            j = np.flatnonzero(data["r"] == 8.)[0]
            energy.append(metrics[j]["energy_plus"])
            if n == 128:
                left.plot(data["time"]/TCIRC, data["plus"][:, j], color=f"C{k}", label=label)
        right.plot([n for n, _ in cases], energy, color=f"C{k}", marker="os^D"[k],
                   fillstyle="none" if k > 1 else "full", ms=5)
    left.axhline(0., color=".5", ls=":", lw=.8)
    left.set(xlim=(.4, 2.5), ylim=(-.10, .11), xlabel=r"$t/t_{\rm circ}$",
             ylabel=r"Mean $A_+(8)/v_c$ at $N=128$")
    right.set(xscale="log", yscale="log", xlabel="Mass resolution parameter $N$",
              ylabel=r"$E_+(8)/(\dot M_0 t_0 v_c^2)$", xlim=(28., 296.), ylim=(.04, .43))
    db.format_axis(right.xaxis, "decimal", ticks=[32, 64, 128, 256])
    db.format_axis(right.yaxis, "decimal", ticks=[.05, .1, .2, .3, .4])
    handles, labels = left.get_legend_handles_labels()
    right.legend(handles, labels, loc="center", ncol=2, fontsize=7.6, columnspacing=.8)
    save(fig, out/"wave_convergence")
    write_table(out/"wave_convergence.csv", rows)


def maps(out, sonic, names=("original", "rotating"), zoom=False):
    """Show the history on common axes and color scales, including the boundary."""
    hot = sonic < 1
    specs = [("vr", r"$\langle \delta v_r \rangle/v_c$", .004, .12),
             ("p", r"$\langle\ln (P/P_i)\rangle$", .006, .2),
             ("rho", r"$\langle\ln (\rho/\rho_i)\rangle$", .004, .12),
             ("entropy", r"$\langle\ln (K/K_i)\rangle$", .002, .06),
             ("mdot", r"$\dot M/\dot M_0-1$", .08, 1.2)]
    fig, axes = db.subplots(2, len(specs), figsize=(12.8, 5.4), sharex=True, sharey=True,
                            layout="constrained")
    images = [[] for _ in specs]
    r = np.linspace(1., 100., 3000)
    out_time, in_time = characteristics(Flow(sonic), r)
    for k, (name, label) in enumerate(zip(names, ("Original", "Coupled"))):
        with np.load(out/f"waves_{name}_rs{sonic:g}.npz") as z:
            data = dict(z)
        for ax, group, (key, text, lin, bound) in zip(axes[k], images, specs):
            values = data[key] - (1. if key == "mdot" else 0.)
            im = ax.pcolormesh(data["time"]/TCIRC, data["r"], values.T, shading="nearest",
                               norm=SymLogNorm(lin, vmin=-bound, vmax=bound),
                               cmap=db.cmap("signed-velocity"), rasterized=True)
            group.append(im)
            if k == 1:
                ax.set_xlabel(r"$t/t_{\rm circ}$")
            if zoom:
                ax.set(xlim=(0., 4.), ylim=(1., 25.), xticks=[0, 1, 2, 3, 4], yticks=[5, 10, 15, 20, 25])
            else:
                ax.set(xlim=(0., 16.), ylim=(1., 100.), xticks=[0, 4, 8, 12, 16], yticks=[10, 30, 50, 70, 90])
        axes[k, 0].set_ylabel(label+"\n"+r"$r/R_{\rm circ}$")
        if hot:
            axes[k, 0].plot(out_time/TCIRC, r, color=".12", ls=(0, (3, 4)), lw=.8)
        axes[k, 0].plot(in_time/TCIRC, r, color=".2", ls=":", lw=1.)
    for j, (group, (_, text, lin, bound)) in enumerate(zip(images, specs)):
        cb = db.shared_colorbar(group, label=text, location="top", layout_axes=axes[:, j],
                                extend="both", aspect=19)
        db.format_axis(cb, "decimal", ticks=[-bound, -lin, 0, lin, bound])
        cb.ax.tick_params(labelsize=7)
    save(fig, out/(("hot" if hot else "cold")+("_launch" if zoom else "_history")))


def propagation(out):
    """Fit the resolved first compression and check the linear reference time."""
    with np.load(out/"waves_original_rs0.1.npz") as z:
        data = dict(z)
    rows = [x for x in pulse_metrics(data, "original") if 4 <= x["r"] <= 20]
    r = np.array([x["r"] for x in rows])
    t = np.array([x["t_peak"] for x in rows])
    slope, intercept = np.polyfit(r, t, 1)
    grid = np.linspace(1., 100., 8193)
    outgoing, incoming = characteristics(Flow(.1), grid)
    linear = np.interp(r, grid, outgoing)
    write_table(out/"propagation.csv", [
        dict(speed=1/slope, launch_at_one=intercept+slope, fit_rms=np.std(t-slope*r),
             linear_speed=(r[-1]-r[0])/(linear[-1]-linear[0]),
             linear_crossing=outgoing[-1]/TCIRC, inward_crossing=incoming[0]/TCIRC)])


def boundary_response(root, out):
    """Look for a return wave beyond the common 16-orbit endpoint."""
    radii = np.array([85., 90.])
    r = np.linspace(1., 100., 9901)
    flow = Flow(.1)
    outgoing, incoming = characteristics(flow, r)
    clock = np.arange(8*128, 20*128+1)/128
    traces = {}
    checks = []
    fig, axes = db.subplots(3, 1, sharex=True, figsize=(7.7, 6.4), layout="constrained")
    for name, label in (("original", "Original"), ("rotating", "Coupled")):
        folder = next((root/f"edge_{name}").glob("n*/rs0.1"))
        _, h, rates, errors = check(folder)
        main = next((root/name).glob("n*/rs0.1"))
        prefix = np.genfromtxt(main/"history.csv", names=True, delimiter=",")
        np.testing.assert_array_equal(h[:len(prefix)], prefix)
        with np.load(main/"rates.npz") as saved:
            for key in ("time", "inward_T", "inward_j", "formed_R"):
                np.testing.assert_array_equal(rates[key][:len(prefix)], saved[key])
        with np.load(main/"final.npz") as saved, np.load(folder/"half_orbit_32.npz") as restart:
            for key in ("U", "points", "time"):
                np.testing.assert_array_equal(restart[key], saved[key])
        checks.append(dict(run=name, prefix=len(prefix), orbits=h["time"][-1]/TCIRC,
                           mass_error=errors[0], angular_error=errors[1], energy_error=errors[2]))
        assert h["time"][-1] == 20*TCIRC
        rate = -np.diff(h["mass_out"])/np.diff(h["time"])/flow.mdot
        t = .5*(h["time"][:-1]+h["time"][1:])/TCIRC
        axes[0].plot(t, rate, label=label)
        traces[name] = np.interp(clock, t, rate)
        if name == "original":
            # The compression arrives sooner than the infinitesimal wave
            # launched at r=1. Anchor travel times to the measured flux dip.
            around = (t > 12.) & (t < 17.5)
            impact = t[around][rate[around].argmin()]
        data = shell_series(folder, radii, stride=2)
        for j, radius in enumerate(radii):
            for key in ("plus", "minus"):
                traces[f"{name}_{radius:g}_{key}"] = np.interp(
                    clock, data["time"]/TCIRC, data[key][:, j])
    axes[0].set_ylabel(r"Boundary $\dot M_{\rm in}/\dot M_0$")
    axes[0].axvline(impact, color=".5", ls=":", lw=1.)
    axes[0].legend(loc="best", ncol=2)
    rows = []
    for ax, radius in zip(axes[1:], radii):
        result = dict(r=radius, impact=impact)
        for k, (key, sign, offset) in enumerate((("plus", "+", outgoing-outgoing[-1]),
                                                ("minus", "-", incoming))):
            # Subtract the matched start at fixed physical time, then remove
            # the small pre-arrival offset. These are shell means, not powers.
            a = traces[f"original_{radius:g}_{key}"]-traces[f"rotating_{radius:g}_{key}"]
            a -= a[clock < 9.5].mean()
            center = impact+np.interp(radius, r, offset)/TCIRC
            gate = (clock >= center-1.) & (clock <= center+2.)
            ax.plot(clock, a, color=f"C{k}", label=rf"$A_{sign}$")
            ax.axvline(center, lw=1., ls=":", color=f"C{k}")
            result[key+"_arrival"] = center
            result[key+"_peak"] = abs(a[gate]).max()
            result[key+"_baseline"] = abs(a[clock < 9.5]).max()
        rows.append(result)
        ax.set_ylabel(r"Original $-$ coupled  $[v_c]$")
        db.context(ax, rf"$r={radius:g}$", loc="upper left")
        ax.axhline(0., color=".5", lw=.6, zorder=0)
    axes[1].legend(loc="upper right", ncol=2)
    axes[2].set(xlabel=r"$t/t_{\rm circ}$", xlim=(8., 20.))
    save(fig, out/"boundary_response")
    write_table(out/"boundary_check.csv", checks)
    write_table(out/"boundary_signals.csv", rows)
    write_table(out/"boundary_series.csv",
                [dict(time=t, **{k: v[i] for k, v in traces.items()}) for i, t in enumerate(clock)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--controls", action="store_true")
    parser.add_argument("--launch", action="store_true", help="Compare the launch across all hot resolutions")
    parser.add_argument("--record", nargs="+", help="Run directories containing N and shell-cap subfolders")
    parser.add_argument("--sonic", type=float, nargs="+", default=[.1, 10.])
    parser.add_argument("--maps", action="store_true")
    parser.add_argument("--boundary", action="store_true", help="Compare the two 20-orbit continuations")
    args = parser.parse_args()
    out = args.root/"diagnostics"
    out.mkdir(parents=True, exist_ok=True)
    with db.style_context(font="helvetica"):
        if args.boundary:
            boundary_response(args.root, out)
        if args.controls:
            ic_check(out)
            initial_profiles(out)
            controls(args.root, out)
            spin_control(args.root, out)
            control_figure(out)
        if args.launch:
            launch_figure(args.root, out)
        for run in args.record or []:
            for sonic in args.sonic:
                record(args.root, out, run, sonic)
        if args.maps:
            for sonic in args.sonic:
                maps(out, sonic)
                if sonic < 1:
                    maps(out, sonic, zoom=True)
                    propagation(out)


if __name__ == "__main__":
    main()
