"""Scratch FP32 timing of one real PLM/HLLC batch. No state is evolved or saved."""

import sys
from time import perf_counter
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from movingmesh import cylindrical as cyl
from movingmesh.cgm import GAMMA, OUTER, Flow, potential
from movingmesh.problems.rotating_flow import ROOT, advance


def explicit_2x2(A, b):
    assert A.shape[-2:] == (2, 2)
    a, c = A[:, 0, :1], A[:, 1, :1]
    b1, d = A[:, 0, 1:], A[:, 1, 1:]
    x, y = b[:, 0], b[:, 1]
    det = a*d-b1*c
    return jnp.stack(((d*x-b1*y)/det, (a*y-c*x)/det), axis=1)


def capture(*args, **kwargs):
    def cast(x):
        if isinstance(x, np.ndarray) and x.dtype.kind in "fiu":
            return x.astype(np.float32 if x.dtype.kind == "f" else np.int32)
        return x
    return tuple(map(cast, args)), kwargs


def first_stage():
    with np.load(ROOT/"n128_cap1536/rs0.1/half_orbit_6.npz") as z:
        mesh, U = cyl.Mesh.sphere(z["points"], OUTER), z["U"]
    dt = cyl.timestep(mesh, U, GAMMA, potential=potential)
    with patch.object(cyl, "_flux", side_effect=StopIteration) as call:
        try:
            advance(Flow(.1), mesh, U, dt)
        except StopIteration:
            return capture(*call.call_args.args, **call.call_args.kwargs)


def time_flux(args, kw, device):
    with jax.default_device(device):
        def step():
            return cyl._flux(*args, **kw)[0]
        f = step()
        assert f.devices() == {device} and f.dtype == np.float32
        result = np.asarray(f)
        assert np.isfinite(result).all()
        times = []
        for _ in range(12):
            t0 = perf_counter()
            np.asarray(step())
            times.append(1000*(perf_counter()-t0))
        print(device, "ms (min, median, max)", np.percentile(times, [0, 50, 100]))
        return result


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", False)
    args, kw = first_stage()
    gpu, cpu = jax.devices()[0], jax.devices("cpu")[0]
    if gpu.platform.lower() != "metal":
        raise SystemExit("Run this probe in a separate jax-metal environment with Metal selected.")
    print("JAX", jax.__version__, "backend", gpu, "shapes", args[0].shape, args[3].shape)
    if "--explicit" in sys.argv:
        with patch.object(jnp.linalg, "solve", explicit_2x2):
            baseline = time_flux(args, kw, cpu)
            test = time_flux(args, kw, gpu)
        print("Metal vs CPU, relative L1 per flux", abs(test-baseline).sum(0)/abs(baseline).sum(0))
    else:
        time_flux(args, kw, gpu)

