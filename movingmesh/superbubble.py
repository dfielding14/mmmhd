"""Continuously driven superbubble in a periodic box or spherical shells."""

import argparse
import csv
import hashlib
from functools import partial
from pathlib import Path
from time import perf_counter, process_time

import jax
import jax.numpy as jnp
import numpy as np
import shapely
from scipy.spatial import cKDTree

from . import mhd
from .adapt import adapt, measure, remap
from .box import GAMMA
from .hydro import batch_size, step, timestep
from .mesh import build
from .radial import Shells
from .transport import label

SCHEMES = ("mass", "thermal", "hybrid", "tracer")
SOURCE_MESHES = ("standard", "protect", "insert")
COLD = 1.
CONTRAST = 100.
CAVITY = .07
RADIUS = .04
POWER = 10.
WIND_T = 1000.
COOLING = 3000.
T_STAR = 10.
F_CRIT = .1
DISK = shapely.Point(.5, .5).buffer(RADIUS, quad_segs=128)


def initial(n, radial=False, dim=2):
    """Uniform radial gas or a pressure-balanced cavity, initially at rest."""
    if radial:
        mesh = Shells((np.arange(n)[:, None] + .5) * (.5/n))
        return mesh, mesh.volume[:, None] * np.array([1., 0., 1./(GAMMA - 1), 0.])
    if dim not in (2, 3):
        raise ValueError("Periodic boxes require two or three dimensions")
    grid = np.indices((n,) * dim).reshape(dim, -1).T
    jitter = np.random.default_rng(7).uniform(-.1, .1, grid.shape)
    mesh = build((grid + .5 + jitter) / n)
    return mesh, cavity_state(mesh)


def cavity_state(mesh):
    """Gas and zero ejecta at rest, with a pressure-balanced launch region."""
    hot = np.linalg.norm(mesh.centroid - .5, axis=1) < CAVITY
    U = np.zeros((len(mesh.points), mesh.points.shape[1]+3))
    U[:, 0] = mesh.volume * np.where(hot, 1 / CONTRAST, 1.)
    U[:, -2] = mesh.volume / (GAMMA - 1)
    return U


def score(U, scheme, m0, e0, t_star=T_STAR):
    """Dimensionless refinement score. The last column is the extensive ejecta mass."""
    mass = U[:, 0] / m0
    if scheme == "mass":
        return mass
    thermal = measure(U[:, :-1], "thermal")
    if scheme == "thermal":
        return thermal / e0
    weight = 1.
    if scheme == "tracer":
        weight = np.clip(U[:, -1] / (F_CRIT * U[:, 0]), 0., 1.)
    elif scheme != "hybrid":
        raise ValueError(f"Unknown refinement scheme {scheme}")
    return np.maximum(mass, weight * thermal / (m0 * t_star / (GAMMA - 1)))


def ambient_response(centroid, U, radius=.3):
    """Signed and outward-only radial momentum in the aperture, plus box ambient K."""
    x = centroid if centroid.shape[1] == 1 else centroid % 1. - .5
    r = np.linalg.norm(x, axis=1)
    ambient = 1. - U[:, -1] / U[:, 0]
    momentum = U[:, 1:-2]
    pr = ambient * (momentum[:, :x.shape[1]] * x).sum(axis=1)
    pr = np.divide(pr, r, out=np.zeros_like(pr), where=(r > 0) & (r < radius))
    kinetic = .5 * ambient * (momentum**2).sum(axis=1) / U[:, 0]
    return pr.sum(), np.maximum(pr, 0.).sum(), kinetic.sum()


def insert_generators(mesh, U, n, *, remap_order=1):
    """Fill gaps on a half-spacing source lattice, retaining all pre-existing sites."""
    spacing = .5 * mesh.box / n
    k = int(RADIUS / spacing)
    if isinstance(mesh, Shells):
        sites = np.arange(1, k+1)[:, None] * spacing
        nearby = mesh.points[:, 0] <= RADIUS + spacing
    else:
        axis = np.arange(-k, k + 1) * spacing
        dim = mesh.points.shape[1]
        sites = np.stack(np.meshgrid(*([axis]*dim)), axis=-1).reshape(-1, dim)
        sites = .5 + sites[np.linalg.norm(sites, axis=1) <= RADIUS]
        nearby = np.linalg.norm(mesh.points - .5, axis=1) <= RADIUS + spacing
    distance, _ = cKDTree(mesh.points[nearby]).query(sites)
    add = sites[distance > .8 * spacing]
    if not len(add):
        return mesh, U, 0
    points = np.vstack((mesh.points, add))
    new = Shells(np.sort(points, axis=0), mesh.box) if isinstance(mesh, Shells) else build(points, mesh.box)
    return new, remap(mesh, new, U, order=remap_order), len(add)


def weights(mesh):
    """Fraction of the fixed source disk or sphere covered by each moving cell."""
    if isinstance(mesh, Shells):
        return np.diff(np.minimum(mesh.edges / RADIUS, 1.)**3)
    if mesh.points.shape[1] == 3:
        return mesh.sphere_weights(RADIUS)
    polygons = mesh.polygons
    # The farthest endpoint of any face bounds the search about each generator.
    reach = .5 * (mesh.distance + mesh.area) + np.linalg.norm(mesh.offset, axis=1)
    selected = np.flatnonzero(np.linalg.norm(mesh.points - .5, axis=1) <= RADIUS + reach.max())
    cells = [shapely.Polygon(polygons[i]) for i in selected]
    area = shapely.area(shapely.intersection(cells, DISK))
    if not np.isclose(area.sum(), DISK.area, rtol=1e-9, atol=0):
        raise ValueError("Incomplete coverage of the source disk")
    w = np.zeros(len(polygons))
    w[selected] = area / area.sum()
    return w


@jax.jit
def _source(U, volume, energy, dt, cooling, ambient_time=None):
    # Symmetric mass/energy injection around exact constant-density cooling.
    dm = energy * ((GAMMA - 1) / WIND_T)
    midmass = U[:, 0] + .5 * dm
    kinetic = .5 * (U[:, 1:-2]**2).sum(axis=1) / midmass
    thermal = U[:, -2] + .5 * energy - kinetic
    if ambient_time is None:
        available = thermal - midmass * COLD / (GAMMA - 1)
        loss = jnp.minimum(cooling * dt * midmass**2 / volume, jnp.maximum(available, 0.))
    else:
        # Cool to the warm branch first. Only the time left below T=4 relaxes.
        rate = cooling * midmass**2 / volume
        cv = midmass / (GAMMA - 1)
        excess = jnp.maximum(thermal - 4. * cv, 0.)
        loss = jnp.minimum(rate * dt, excess)
        remaining = jnp.where(excess > 0, jnp.maximum(0., dt - excess / rate), dt)
        equilibrium = jnp.clip((volume / midmass)**2, .25, 4.)
        loss += (thermal - loss - cv * equilibrium) * -jnp.expm1(-remaining / ambient_time)
    result = U.at[:, 0].add(dm).at[:, -2].add(energy - loss).at[:, -1].add(dm)
    return result, loss


def source_budget(mesh, U, w, dt, power, cooling=COOLING, ambient_time=None):
    """Return the state and separate energy losses and gains from the thermal law."""
    n = len(U)
    idx = np.minimum(np.arange(batch_size(n)), n - 1)
    new, loss = _source(U[idx], mesh.volume[idx], (power * dt) * w[idx], dt, cooling, ambient_time)
    loss = np.asarray(loss)[:n]
    return np.asarray(new)[:n], np.maximum(loss, 0.).sum(), np.maximum(-loss, 0.).sum()


def source(mesh, U, w, dt, power, cooling=COOLING):
    """Apply the original wind and cooling-only law."""
    return source_budget(mesh, U, w, dt, power, cooling)[:2]


def ism_state(data):
    """Load the physical state of a prepared box and append zero ejecta mass."""
    grid = build(data["points"])
    state = data["U"]
    if "mhd_U" in data:
        grid = mhd.restore_field(grid, data)
        state = data["mhd_U"]
    return grid, np.column_stack((state, np.zeros(len(state))))


def initial_id(grid, U):
    magnetic = isinstance(grid, mhd.Field)
    mesh = grid.mesh if magnetic else grid
    digest = hashlib.sha256(mesh.points.tobytes() + U.tobytes())
    if magnetic:
        digest.update(grid.a.tobytes() + grid.mean.tobytes())
        if isinstance(grid, mhd.Field3D) and np.any(grid.geometry.scale != 1.):
            digest.update(grid.geometry.scale.tobytes())
    return digest.hexdigest()


def run(scheme, n=96, end=.05, control=False, output=None, ism=None, observe=None, t_star=T_STAR,
        source_mesh="standard", radial=False, conductivity=0., viscosity=0., magnetic_field=None,
        remap_order=1, dim=None, parallel_conductivity=0., target_scale=1., match_clock=False):
    if match_clock and not control:
        raise ValueError("Only a control can replay the driven clock")
    if remap_order not in (1, 2):
        raise ValueError("Remap order must be 1 or 2")
    if scheme not in SCHEMES or n < 16 or not 0 < end < np.inf:
        raise ValueError("Require a known scheme, n >= 16 and a finite positive duration")
    if not 0 < t_star < np.inf or (scheme in ("mass", "thermal") and t_star != T_STAR):
        raise ValueError("Use a positive finite T_star only with hybrid or tracer refinement")
    if not 0 < target_scale < np.inf:
        raise ValueError("Target scale must be finite and positive")
    if source_mesh not in SOURCE_MESHES:
        raise ValueError("Unknown injection mesh policy")
    if radial and (ism is not None or dim is not None):
        raise ValueError("Spherical shells cannot use a periodic ISM or --dim")
    if radial and magnetic_field is not None:
        raise ValueError("A uniform magnetic field breaks spherical symmetry")
    ambient_time = .025 if radial else None
    if ism is None:
        grid, U = initial(n, radial, 2 if dim is None else dim)
    else:
        with np.load(ism) as state:
            ambient_time = float(state["ambient_time"])
            if dim is not None and dim != state["points"].shape[1]:
                raise ValueError("ISM dimension differs from requested box")
            if (state["n"] != n or state["gamma"] != GAMMA or state["cavity"] != CAVITY
                    or not 0 < ambient_time < np.inf):
                raise ValueError("ISM snapshot differs in resolution, gamma, cavity or cooling")
            grid, U = ism_state(state)
    if magnetic_field is not None:
        if isinstance(grid, mhd.Field):
            raise ValueError("The ISM already contains a magnetic field")
        grid, U = mhd.magnetize(grid, U, magnetic_field)
    magnetic = isinstance(grid, mhd.Field)
    mesh = grid.mesh if magnetic else grid
    dim = mesh.points.shape[1]
    if not magnetic and parallel_conductivity != 0:
        raise ValueError("Field-aligned conduction requires a magnetic field")
    fluid = mhd.gas(grid, U) if magnetic else U
    initial_cells = len(U)
    m0, e0 = U[:, 0].mean(), measure(fluid[:, :-1], "thermal").mean()
    if magnetic:
        limit_dt, evolve, refine = mhd.timestep, mhd.step, mhd.adapt
        thermal_source = partial(mhd.apply_source, source_budget)
    else:
        limit_dt, evolve, refine, thermal_source = timestep, step, adapt, source_budget
    energy_col = 4 if magnetic else -2
    digest = initial_id(grid, U)
    power = 0. if control else POWER
    if output is None and radial:
        output = f"output/radial{n}"
    if output is None:
        output = "output/superbubble96" if dim == 2 else f"output/superbubble3d_{n}"
        if ism is not None:
            output = Path(ism).parent
        if magnetic_field is not None:
            output = Path(output) / "mhd"
    if t_star != T_STAR:
        output = Path(output) / f"T{t_star:g}"
    if target_scale != 1.:
        output = Path(output) / f"scale{target_scale:g}"
    if source_mesh != "standard":
        output = Path(output) / source_mesh
    directory = Path(output) / scheme / ("control" if control else "driven")
    if match_clock:
        driven = directory.with_name("driven")
        with np.load(driven / "final.npz") as saved:
            if saved["initial_id"] != digest or saved["time"] != end or saved["power"] != POWER:
                raise ValueError("Driven clock requires the same initial state and end time")
            settings = dict(scheme=scheme, T_star=t_star, target_scale=target_scale,
                            source_mesh=source_mesh, remap_order=remap_order, ambient_time=ambient_time or 0.,
                            viscosity=label(viscosity), conductivity=label(conductivity),
                            parallel_conductivity=label(parallel_conductivity))
            if any(saved[key] != value for key, value in settings.items()):
                raise ValueError("Driven clock requires matching refinement, cooling and transport settings")
        times = np.loadtxt(driven / "history.csv", delimiter=",", skiprows=1, usecols=1, ndmin=1)
        if times[0] != 0 or times[-1] != end or not np.all(np.diff(times) > 0):
            raise ValueError("Invalid driven clock")
        directory = directory.with_name("synchronized")
    directory.mkdir(parents=True, exist_ok=True)

    def indicator(state):
        return score(state, scheme, m0, e0, t_star)

    source_volume = DISK.area if dim == 2 else 4*np.pi/3 * RADIUS**3
    transport = dict(conductivity=conductivity, viscosity=viscosity)
    if magnetic:
        transport["parallel_conductivity"] = parallel_conductivity

    def inject(grid, state, shares, duration):
        after, loss, heat = thermal_source(grid, state, shares, duration, power, ambient_time=ambient_time)
        # Apportion net cooling in a straddling cell by its overlap with the source.
        net = state[:, energy_col] + power * duration * shares - after[:, energy_col]
        volume = grid.mesh.volume if magnetic else grid.volume
        inside = (source_volume * shares / volume) @ net
        return after, loss, heat, inside

    def advance(grid, state, shares, dt):
        for attempt in range(10):
            first, loss, heat, inside = inject(grid, state, shares, dt/2)
            try:
                if dt > 1.1 * limit_dt(grid, first, GAMMA, **transport):
                    raise FloatingPointError("Wind reduced the timestep limit")
                result = evolve(grid, first, dt, GAMMA, pressure_work=True, **transport)
                return dt, attempt, result, (loss, heat, inside)
            except FloatingPointError:
                if attempt == 9:
                    raise
                dt *= .5

    def partition(grid, state):
        momentum = state[:, 1:energy_col] if magnetic else state[:, 1:-2]
        kinetic = .5*((momentum**2).sum(axis=1)/state[:, 0]).sum()
        magnetic_energy = mhd.magnetic_energy(grid, state).sum() if magnetic else 0.
        return np.array([kinetic, magnetic_energy])

    w = weights(mesh)
    # Compile both JAX kernels on a discarded step, identical for all schemes.
    dt = limit_dt(grid, U, GAMMA, **transport)
    if radial:
        dt = min(dt, 1e-6)
    advance(grid, U, w, dt)
    t = radiated = heating = pressure_work = 0.
    count = updates = splits = merges = retries = inserted = 0
    wind_step, mesh_due = 0, True
    insertion_change, adaptation_change = np.zeros(2), np.zeros(2)
    E0 = U[:, energy_col].sum()
    tagged_input = source_net_loss = 0.
    with (directory / "history.csv").open("w", newline="") as f:
        log = csv.writer(f)
        momentum = "momentum_r" if radial else "px py"
        if dim == 3 and not magnetic:
            momentum += " pz"
        log.writerow(f"step time cells mass {momentum} energy tag thermal injected radiated residual "
                     "updates splits merges retries wall_s cpu_s source_neff heating "
                     "ambient_pr ambient_pout ambient_kinetic pressure_work inserted tagged_input "
                     "source_net_loss insert_dK insert_dB adapt_dK adapt_dB".split()
                     + (mhd.HISTORY if magnetic else []))
        wall, cpu = perf_counter(), process_time()
        while True:
            if source_mesh == "insert" and mesh_due and t < end:
                old_grid, old_U = grid, U
                proposal = insert_generators(mesh, U, n, remap_order=remap_order)
                grid, U, added = mhd.accept_remap(grid, U, proposal) if magnetic else proposal
                mesh = grid.mesh if magnetic else grid
                if added:
                    insertion_change += partition(grid, U)-partition(old_grid, old_U)
                    inserted += added
                    w = weights(mesh)
            fluid = mhd.gas(grid, U) if magnetic else U
            if observe is not None:
                observe(t, mesh, fluid)
            total = U.sum(axis=0)
            if magnetic:
                total = total[[0, 1, 2, 4, -1]]
            extra = mhd.diagnostics(grid, U) if magnetic else ()
            thermal = measure(fluid[:, :-1], "thermal").sum()
            residual = U[:, energy_col].sum() - E0 - power*t + radiated - heating
            log.writerow([count, t, len(U), *total, thermal, power*t, radiated, residual,
                          updates, splits, merges, retries, perf_counter()-wall, process_time()-cpu,
                          0. if control else 1. / np.dot(w, w), heating,
                          *ambient_response(mesh.centroid, fluid), pressure_work, inserted, tagged_input,
                          source_net_loss, *insertion_change, *adaptation_change, *extra])
            if count % 50 == 0:
                f.flush()
            if t >= end:
                break
            dt = min(limit_dt(grid, U, GAMMA, **transport), end - t)
            if match_clock:
                # A control may need shorter fluid steps between wind mesh decisions.
                remaining = times[wind_step+1] - t
                dt = remaining if remaining <= dt + np.spacing(end) else remaining / np.ceil(remaining / dt)
            dt, failed, (grid, gas, work), (loss1, heat1, inside1) = advance(grid, U, w, dt)
            retries += failed
            updates += len(U)
            # Weight each half of the wind by the ejecta fraction just before deposition.
            tagged_input += .5 * power * dt * (w @ (U[:, -1] / U[:, 0]))
            mesh = grid.mesh if magnetic else grid
            w = weights(mesh)
            tagged_input += .5 * power * dt * (w @ (gas[:, -1] / gas[:, 0]))
            U, loss2, heat2, inside2 = inject(grid, gas, w, dt/2)
            source_net_loss += inside1 + inside2
            radiated += loss1 + loss2
            heating += heat1 + heat2
            pressure_work += work
            count += 1
            if match_clock and dt < remaining:
                t += dt
                mesh_due = False
                continue
            wind_step += 1
            t = times[wind_step] if match_clock else t + dt
            mesh_due = wind_step % 5 == 0
            if mesh_due:
                protected = None
                if source_mesh != "standard":
                    protected = (mesh.points[:, 0] <= RADIUS if radial else
                                 np.linalg.norm(mesh.points - .5, axis=1) <= RADIUS)
                old_grid, old_U = grid, U
                grid, U, ns, nm = refine(grid, U, indicator, target_scale, check_merged=True,
                                         protected=protected, remap_order=remap_order)
                mesh = grid.mesh if magnetic else grid
                splits += ns
                merges += nm
                if ns or nm:
                    adaptation_change += partition(grid, U)-partition(old_grid, old_U)
                    w = weights(mesh)
    np.savez(directory / "final.npz", points=mesh.points, centroid=mesh.centroid,
             volume=mesh.volume, U=fluid[:, :-1], tag=U[:, -1], gamma=GAMMA, n=n, time=t,
             scheme=scheme, power=power, cooling=COOLING, wind_T=WIND_T,
             cold=COLD if ambient_time is None else .25, ambient_time=ambient_time or 0.,
             initial_id=digest, source_mesh=source_mesh, inserted=inserted, remap_order=remap_order,
             radius=RADIUS, cavity=0. if radial else CAVITY, contrast=1. if radial else CONTRAST,
             box=mesh.box, dim=dim, initial_cells=initial_cells, m0=m0, e0=e0,
             parallel_conductivity=label(parallel_conductivity),
             conductivity=label(conductivity), viscosity=label(viscosity),
             T_star=t_star, f_crit=F_CRIT, target_scale=target_scale, seed=7, pressure_work=pressure_work,
             **(mhd.snapshot(grid, U) if magnetic else {}))
    print(f"{directory}  t={t:g}  {count} steps  {len(U)} cells  "
          f"radiated={radiated:.6g}  residual={residual:.2e}  {perf_counter()-wall:.1f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scheme", choices=SCHEMES)
    parser.add_argument("--control", action="store_true")
    parser.add_argument("--n", type=int, default=96)
    parser.add_argument("--end", type=float, default=.05)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--ism", type=Path, help="Common initial.npz from prepare_ism.py")
    parser.add_argument("--radial", action="store_true", help="1D spherical shells in uniform gas")
    parser.add_argument("--dim", type=int, choices=(2,3), help="periodic box dimension (default 2 or infer from ISM)")
    parser.add_argument("--remap-order", type=int, choices=(1, 2), default=1)
    parser.add_argument("--conductivity", type=float, default=0., help="Fourier thermal conductivity")
    parser.add_argument("--parallel-conductivity", type=float, default=0.,
                        help="additional conductivity along the magnetic field")
    parser.add_argument("--viscosity", type=float, default=0., help="dynamic shear viscosity")
    parser.add_argument("--magnetic-field", type=float, nargs=3, metavar=("BX", "BY", "BZ"),
                        help="uniform initial field, with magnetic permeability one")
    parser.add_argument("--t-star", type=float, default=T_STAR, help="Hybrid crossover temperature")
    parser.add_argument("--target-scale", type=float, default=1.,
                        help="multiply refinement targets without changing the initial mesh or source lattice")
    parser.add_argument("--source-mesh", choices=SOURCE_MESHES, default="standard",
                        help="Normal adaptation, veto merges at the source, or also insert generators")
    run(**vars(parser.parse_args()))
