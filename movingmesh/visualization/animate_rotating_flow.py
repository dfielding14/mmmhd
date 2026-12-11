"""Animate matched rotating flows from recorded steps or high-cadence replays."""

import argparse
from collections import defaultdict
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import cmasher as cmr
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, Normalize, PowerNorm, SymLogNorm
from scipy.spatial import cKDTree

from movingmesh import cylindrical as cyl
from movingmesh.cgm import GAMMA, OUTER, TCIRC, TVIR, Flow
from movingmesh.visualization.plotting import db
from movingmesh.problems.rotating_flow import ROOT, archived_remap, checkpoints, interval, refine

RUN = ROOT/"n128_cap1536"
CASES = (.1, 10.)
CADENCE = 256
FPS = 30
WIDTH, HEIGHT = 2560, 1440


def replay(job):
    """Follow the original CFL steps from one saved state to the next."""
    root, sonic, block = job
    start = perf_counter()
    case = root/f"rs{sonic:g}"
    frames = root/"movies"/"frames"/case.name
    frames.mkdir(parents=True, exist_ok=True)
    h = np.genfromtxt(case/"history.csv", delimiter=",", names=True)
    saves = checkpoints(case)
    with np.load(saves[block+1]) as target:
        archived = archived_remap(target)
        solver = str(target.get("solver", "reference"))
        subcycles = int(target.get("subcycles", 1))
    with np.load(saves[block]) as z:
        m = cyl.Mesh.sphere(z["points"], float(z["outer"]), int(z["segments"]),
                            incremental=solver != "reference")
        U, t = z["U"], float(z["time"])
        resolution, cap = int(z["resolution"]), int(z["shell_cap"])
        beta = float(z.get("thermal_weight", 0.))
        thermal_radius = float(z.get("thermal_radius", 1.))
    flow = Flow(sonic)
    i = block*64
    step = int(h["step"][i])
    assert t == h["time"][i]
    counters = defaultdict(float)
    retries = int(h["retries"][i])
    first = block*(CADENCE//2) + int(block > 0)
    last = (block+1)*(CADENCE//2)
    # A previous run may have stopped exactly at this checkpoint, then
    # resumed. Reproduce the shortened final step in that interval alone.
    stop = h["time"][i+64]
    limit = stop if stop == last*TCIRC/CADENCE else h["time"][-1]
    for frame in range(first, last+1):
        # Sample the first accepted state at or past the nominal frame time.
        # Never shorten the timestep to hit a frame.
        while t < frame*TCIRC/CADENCE:
            m, U, dt, steps, _, rejected, *_ = interval(flow, m, U, limit-t, step, counters,
                                                        solver, subcycles)
            t += dt
            step += steps
            retries += rejected
            if step % 5 == 0:
                m, U, *_ = refine(flow, m, U, resolution, cap, thermal_weight=beta,
                                  thermal_radius=thermal_radius, archived_centroids=archived)
        if frame % 2 == 0:
            row = h[frame//2]
            assert t == row["time"] and step == row["step"] and len(U) == row["cells"]
            assert retries == row["retries"]
            np.testing.assert_array_equal(U[:, [0, 2]].sum(axis=0),
                                          [row["mass"], row["angular"]])
        np.savez(frames/f"{frame:04d}.npz", time=t, step=step, points=m.points,
                 centroid=m.centroid, q=cyl.primitive(m, U, GAMMA),
                 **({"solver": solver} if solver != "reference" else {}))
    with np.load(saves[block+1]) as reference:
        np.testing.assert_array_equal(m.points, reference["points"])
        np.testing.assert_array_equal(U, reference["U"])
    return (f"{case.name}  frames {first:04d}–{last:04d}  step {step}  "
            f"matched {saves[block+1].name} exactly  {perf_counter()-start:.1f} s")


def record(root, jobs):
    work = [(root, s, k) for s in CASES for k in range(len(checkpoints(root/f"rs{s:g}"))-1)]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        results = [pool.submit(replay, task) for task in work]
        for result in results:
            print(result.result(), flush=True)
    frame_times(root)


def frame_times(root):
    """Keep the two actual CFL times next to the common movie clock."""
    folder = root/"movies"
    frames = np.arange(len(list((folder/"frames"/"rs0.1").glob("*.npz"))))
    rows = np.genfromtxt(root/"rs0.1"/"history.csv", delimiter=",", names=True)
    stride, remainder = divmod(len(frames)-1, len(rows)-1)
    if remainder or stride not in (1, 2):
        raise ValueError("Need a complete sequence of 128 or 256 frames per orbit")
    cadence = 128*stride
    columns = [frames, frames/cadence]
    header = ["frame", "nominal_t_over_tcirc"]
    for sonic in CASES:
        case = f"rs{sonic:g}"
        times, steps = [], []
        for i in frames:
            with np.load(folder/"frames"/case/f"{i:04d}.npz") as z:
                times.append(float(z["time"]))
                steps.append(int(z["step"]))
        h = np.genfromtxt(root/case/"history.csv", delimiter=",", names=True)
        np.testing.assert_array_equal(times[::stride], h["time"])
        np.testing.assert_array_equal(steps[::stride], h["step"])
        np.testing.assert_allclose(h["time"][-1]/TCIRC, frames[-1]/cadence, atol=1.e-12)
        assert np.all(np.diff(steps) > 0)
        columns.extend([np.array(times)/TCIRC, steps])
        header.extend([case+"_t_over_tcirc", case+"_step"])
    np.savetxt(folder/"frame_times.csv", np.column_stack(columns), delimiter=",",
               header=",".join(header), comments="", fmt=["%d", "%.9g", "%.17g", "%d", "%.17g", "%d"])
    return len(frames), cadence


def pixels(size, full):
    """One Voronoi lookup per pixel, sharing the mirrored half in the full view."""
    x = (np.arange(size)+.5)/size
    if not full:
        R, z = np.meshgrid(3*x, 3*x-1.5)
        return np.stack((R, z), axis=-1), None
    R, z = np.meshgrid(OUTER*(2*x[size//2:]-1), OUTER*(2*x-1))
    # Distance to the inscribed 128-facet surface along a ray.
    angle = np.pi/128
    delta = np.arctan2(z, R) % angle-angle/2
    inside = np.hypot(R, z)*np.cos(delta) <= OUTER*np.cos(angle/2)
    return np.stack((R[inside], z[inside]), axis=-1), inside


def fields(data, flow, full, ic="legacy"):
    R, z = data["centroid"].T
    rho, vR, rotation, vz, p = data["q"].T
    vr = (R*vR+z*vz)/np.hypot(R, z)
    values = [rho/flow.rho_ref, p/rho/TVIR, rotation, -vr/np.sqrt(GAMMA*p/rho)]
    if full:
        # Subtract the matching initial condition at the *current*
        # centroids. This avoids differencing two unrelated tessellations.
        q0 = flow.initial(data["centroid"], ic)
        values.append(vr-(R*q0[:, 1]+z*q0[:, 3])/np.hypot(R, z))
    return values


def canvas(root, full, cadence=CADENCE):
    """Fixed scales, positions and color keys for the entire movie."""
    specs = [(db.cmap("density"), LogNorm(1.e-4 if full else .02, 200. if full else 500.),
              r"Density  $\rho/\rho_{\rm ref}$", [1.e-4, .01, 1, 100] if full else [.1, 1, 10, 100]),
             (cmr.ember, PowerNorm(4, 0., 1.4) if full else LogNorm(.015, 1.6),
              r"Temperature  $T/T_{\rm vir}$", [0., .8, 1., 1.2, 1.4] if full else [.03, .1, .3, 1.]),
             (cmr.ocean, LogNorm(.001, 1.5) if full else Normalize(0., 1.5),
              r"Rotation  $v_\phi/v_c$", [.001, .01, .1, 1.] if full else [0., .5, 1., 1.5]),
             (db.cmap("signed-velocity"), SymLogNorm(.04 if full else .5, vmin=-16., vmax=16.),
              r"Inward Mach  $-v_r/c_s$", [-10., -.1, 0., .1, 10.] if full else [-10., -1., 0., 1., 10.])]
    if full:
        specs.append((db.cmap("signed-velocity"), SymLogNorm(.005, vmin=-.1, vmax=.1),
                      r"Radial change  $\Delta v_r/v_c$", [-.1, -.01, 0., .01, .1]))
    n = len(specs)
    size, gap = (426, 64) if full else (486, 60)
    left = (WIDTH-n*size-(n-1)*gap)//2 + 40
    fig, axes = db.subplots(2, n, figsize=(16, 9), dpi=160, layout="none", sharex=True, sharey=True)

    def box(x, y, w, h):
        return [x/WIDTH, 1-(y+h)/HEIGHT, w/WIDTH, h/HEIGHT]

    extent = (-100., 100., -100., 100.) if full else (0., 3., -1.5, 1.5)
    layers = [[], []]
    tags = []
    vectors = []
    pixels_xy, inside = pixels(size, full)
    if not full:
        sample = np.s_[24::44, 24::44]
        X, Z = pixels_xy[sample].transpose(2, 0, 1)
        show = (Z < 1.2) | (X > 1.35)
    for j, (cmap, norm, title, ticks) in enumerate(specs):
        x = left+j*(size+gap)
        for k, sonic in enumerate(CASES):
            ax = axes[k, j]
            ax.set_position(box(x, 130+k*(size+(42 if full else 24)), size, size))
            im = ax.imshow(np.full((2, 2), norm.vmax), extent=extent, interpolation="nearest",
                           origin="lower", aspect="equal", norm=norm, cmap=cmap)
            layers[k].append(im)
            ax.set_xticks([-100, -50, 0, 50, 100] if full else [0, 1, 2, 3])
            ax.set_yticks([-100, -50, 0, 50, 100] if full else [-1, 0, 1])
            ax.tick_params(labelbottom=k == 1, labelleft=j == 0, labelsize=11)
            if k == 1:
                ax.set_xlabel(r"$x/R_{\rm circ}$" if full else r"$R/R_{\rm circ}$")
            if j == 0:
                ax.set_ylabel(r"$z/R_{\rm circ}$")
                if not full:
                    uv = np.zeros(show.sum())
                    vectors.append(ax.quiver(X[show], Z[show], uv, uv, color="white", alpha=.82,
                                             scale=17, width=.004, pivot="middle"))
                tag = db.context(ax, rf"$R_{{\rm sonic}}/R_{{\rm circ}}={sonic:g}$",
                                 color=f"C{k}", fontsize=13, bbox=None)
                db.outline(tag, color="#11151c", width=3.5)
                tags.append(tag)
        cax = fig.add_axes(box(x, 61, size, 18))
        cb = db.shared_colorbar([row[j] for row in layers], cax=cax, orientation="horizontal",
                                label=title, ticks=ticks)
        cb.ax.xaxis.set_label_position("top")
        cb.ax.tick_params(labelsize=11)
        if j == 1 or j >= 3:
            db.format_axis(cb, "decimal", ticks=ticks)

    # A live time series uses the recorded sink integrals, without smoothing.
    top = 1168 if full else 1236
    trace = fig.add_axes(box(left+580, top, n*size+(n-1)*gap-580, 1342-top))
    trace.set(xlabel=r"$t/t_{\rm circ}$", ylabel=r"$\dot M_\star/\dot M_0$")
    trace.tick_params(labelsize=11)
    trace.axhline(1., color=".6", ls=":", lw=1.)
    rates, configs = [], []
    for k, s in enumerate(CASES):
        case = root/f"rs{s:g}"
        h = np.genfromtxt(case/"history.csv", names=True, delimiter=",")
        with np.load(case/"initial.npz") as z:
            y = np.diff(h["mass_star"])/np.diff(h["time"])/float(z["mdot"])
            configs.append((str(z.get("ic", "legacy")), float(z.get("thermal_weight", 0.)),
                            int(z["resolution"]), float(z.get("thermal_radius", 1.))))
        t = .5*(h["time"][1:]+h["time"][:-1])/TCIRC
        line, = trace.plot([], [], color=f"C{k}", ls=("-", "--")[k], lw=1.8)
        rates.append((line, t, y))
    assert configs[0] == configs[1]
    ic, beta, resolution, thermal_radius = configs[0]
    duration = h["time"][-1]/TCIRC
    ymax = max(1.16, 1.05*max(y.max() for _, _, y in rates))
    trace.set(xlim=(0., duration), ylim=(0., ymax), yticks=np.arange(0., ymax, .5),
              xticks=np.arange(0., duration+1.e-6, max(1, np.ceil(duration/8))))
    cursor = trace.axvline(0., lw=1., color="white", alpha=.8)
    fig.text(left/WIDTH, 1-top/HEIGHT, r"Full halo   $R=|x|$" if full else "Inner disk",
             va="top", color="#b8c4d3", fontsize=14)
    stamp = fig.text(left/WIDTH, 1-(top+58)/HEIGHT, r"$t/t_{\rm circ}=0.000$", va="top", fontsize=21)
    if duration > 4 or ic != "legacy" or beta:
        name = {"legacy": "Original", "rotating": "Rotating", "smooth": "Smooth"}[ic]
        suffix = rf"    $r_w={thermal_radius:g}$" if thermal_radius != 1. else ""
        fig.text(left/WIDTH, 1-(top+128)/HEIGHT,
                 rf"{name} ICs     $N={resolution}$     $\beta={beta:g}$"+suffix, va="top",
                 color="#b8c4d3", fontsize=12)
    db.polish(fig)
    # The cinema canvas is fixed at 2560 x 1440 at 160 dpi.
    db.audit(fig, strict=True, ignore=("figure.size", "figure.dpi"))
    artists = [*layers[0], *layers[1], *vectors, *tags, stamp, cursor, *(line for line, _, _ in rates)]
    for obj in artists:
        obj.set_visible(False)
    fig.canvas.draw()
    background = fig.canvas.copy_from_bbox(fig.bbox)
    for obj in artists:
        obj.set_visible(True)
    flows = [Flow(s) for s in CASES]

    def draw(index, states):
        fig.canvas.restore_region(background)
        for k, d in enumerate(states):
            cells = cKDTree(d["points"]).query(pixels_xy)[1]
            if full:
                half = np.full(inside.shape, -1, dtype=int)
                half[inside] = cells
                cells = np.column_stack((half[:, ::-1], half))
            for im, value in zip(layers[k], fields(d, flows[k], full, ic)):
                lut = im.to_rgba(value, bytes=True)
                if full:
                    lut = np.vstack((lut, np.zeros((1, 4), np.uint8)))
                im.set_data(lut[cells])
                im.axes.draw_artist(im)
            if not full:
                vR, vz = d["q"][cells[sample][show]][:, [1, 3]].T
                speed = np.maximum(.05, np.hypot(vR, vz))
                vectors[k].set_UVC(vR/speed, vz/speed)
                vectors[k].axes.draw_artist(vectors[k])
            tags[k].axes.draw_artist(tags[k])
            line, t, y = rates[k]
            stop = index//(cadence//128)
            line.set_data(t[:stop], y[:stop])
            trace.draw_artist(line)
        stamp.set_text(rf"$t/t_{{\rm circ}}={index/cadence:.3f}$")
        fig.draw_artist(stamp)
        cursor.set_xdata([index/cadence]*2)
        trace.draw_artist(cursor)
        return fig.canvas.buffer_rgba()

    return fig, draw


def encode(path, frames):
    """Stream RGBA frames to one H.264 file, holding the first and last states."""
    command = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba",
               "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "pipe:0", "-an",
               "-vf", "tpad=start=15:stop=30:start_mode=clone:stop_mode=clone,scale=out_color_matrix=bt709",
               "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
               "-pix_fmt", "yuv420p", "-c:v", "libx264", "-threads", "4", "-crf", "16",
               "-preset", "fast", "-movflags", "+faststart", str(path)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as writer:
        for index, rgba in enumerate(frames):
            writer.stdin.write(rgba)
            if index % 128 == 0:
                print(path.stem, index, flush=True)
    if writer.returncode:
        raise subprocess.CalledProcessError(writer.returncode, command)


def render(root, view):
    folder = root/"movies"
    count, cadence = frame_times(root)
    with db.style_context(theme="talk", font="fira"):
        fig, draw = canvas(root, view == "full", cadence)

        def frames():
            for index in range(count):
                states = []
                for s in CASES:
                    with np.load(folder/"frames"/f"rs{s:g}"/f"{index:04d}.npz") as z:
                        states.append(dict(z))
                yield draw(index, states)

        encode(folder/f"{view}.mp4", frames())
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("record", "full", "zoom"))
    parser.add_argument("--root", type=Path, default=RUN)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.action == "record":
        record(args.root, args.jobs)
    else:
        render(args.root, args.action)
