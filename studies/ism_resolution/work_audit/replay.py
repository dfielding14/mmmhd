"""Read-only replay of a completed 96² ISM run. Run once per scheme and kind with PYTHONPATH=."""
from collections import defaultdict
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from movingmesh import hydro, superbubble as sb

ROOT = Path("output/superbubble_ism96_work")
OUT = Path("output/ism_resolution/work_audit")


def ambient(U):
    return np.sum((1 - U[:, 4] / U[:, 0]) * U[:, 3])


@jax.jit
def powers(u, gamma, i, j, di, dj, normal, area, speed):
    """Independent evaluation using the same two PLM/HLLC stage states."""
    q = hydro.primitive(u[:, :4], gamma)
    left, right = hydro._plm(q, i, j, di, dj, area)
    _, pv = hydro.hllc(left, right, normal, speed, gamma, pressure_work=True)
    f = jnp.clip(u[:, 4] / u[:, 0], 0., 1.)
    temperature = q[:, 3] / q[:, 0]
    def power(a):
        return jnp.sum(area * pv * (a[i] - a[j]))
    return jnp.array([power(f), power(jnp.minimum(f/.1, 1.)),
                      *(power((temperature > cut).astype(float)) for cut in (10., 30., 100.))])


def replay(scheme, kind):
    ref = ROOT / scheme / kind
    history = np.genfromtxt(ref / "history.csv", names=True, delimiter=",")
    assert history["retries"][-1] == 0
    old_rate, old_step, old_adapt, old_source = hydro._rate, sb.step, sb.adapt, sb.source_budget
    budget = defaultdict(float)
    stages = []

    def rate(*args):
        stages.append(powers(*args))
        return old_rate(*args)

    def step(mesh, U, dt, gamma, **kwargs):
        stages.clear()
        result = old_step(mesh, U, dt, gamma, **kwargs)
        if kwargs.get("pressure_work"):
            assert len(stages) == 2
            w = .5 * dt * (np.asarray(stages[0]) + np.asarray(stages[1]))
            np.testing.assert_allclose(w[0], result[2], atol=1e-13, rtol=1e-11)
            for name, value in zip(("W_f", "W_capped_f", "W_T10", "W_T30", "W_T100"), w):
                budget[name] += value
            budget["hydro_other"] += ambient(result[1]) - ambient(U) - result[2]
        return result

    def inject(mesh, U, w, dt, power, **kwargs):
        result = old_source(mesh, U, w, dt, power, **kwargs)
        new = result[0]
        # The thermal step is bracketed by identical half-increments of tagged mass and energy.
        a = U[:, 0] - U[:, 4]
        m_mid = .5 * (U[:, 0] + new[:, 0])
        e_half = .5 * power * dt * w
        change = new[:, 3] - U[:, 3] - 2. * e_half
        thermal = np.sum((a / m_mid) * change)
        budget["thermal_sources"] += thermal
        budget["direct_wind"] += ambient(new) - ambient(U) - thermal
        budget["wind_weighted_f_mid"] += (2 * e_half) @ (1 - a / m_mid)
        return result

    def adapt(mesh, U, *args, **kwargs):
        result = old_adapt(mesh, U, *args, **kwargs)
        budget["remap"] += ambient(result[1]) - ambient(U)
        return result

    def observe(t, mesh, U):
        if t == 0:
            budget.clear()  # discard JAX warmup
            budget["initial_ambient"] = ambient(U)
        budget["final_ambient"] = ambient(U)

    with TemporaryDirectory() as folder, patch.object(sb, "step", step), patch.object(sb, "adapt", adapt), \
            patch.object(sb, "source_budget", inject), patch.object(hydro, "_rate", rate):
        sb.run(scheme, control=kind=="control", output=folder, ism=ROOT/"initial.npz", observe=observe)
        replayed = Path(folder)/scheme/kind
        h = np.genfromtxt(replayed/"history.csv", names=True, delimiter=",")
        for key in history.dtype.names:
            if key not in ("wall_s", "cpu_s"):
                np.testing.assert_array_equal(h[key], history[key])
        with np.load(ref/"final.npz") as a, np.load(replayed/"final.npz") as b:
            for key in a.files:
                np.testing.assert_array_equal(a[key], b[key])
    budget["closure"] = budget["final_ambient"]-budget["initial_ambient"]-sum(
        budget[k] for k in ("W_f","hydro_other","remap","thermal_sources","direct_wind"))
    assert abs(budget["closure"]) < 1e-12
    assert abs(budget["W_f"]-history["pressure_work"][-1]) < 1e-12
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/f"{scheme}_{kind}.json").write_text(json.dumps(budget, indent=2)+"\n")
    print(dict(budget))


if __name__ == "__main__":
    replay(*sys.argv[1:])
