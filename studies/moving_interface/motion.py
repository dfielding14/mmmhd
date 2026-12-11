"""Reconstruct the actual piecewise-linear Voronoi generator paths in the 64-cell blast."""
from pathlib import Path
from unittest.mock import patch

import numpy as np
from matplotlib.animation import FFMpegWriter
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from scipy.spatial import cKDTree

from fixed_control import fixed
from movingmesh import multirate as mr
from movingmesh.cylmesh import Mesh
from movingmesh.visualization.plotting import db, plt
from movingmesh.benchmarks.validate_fast_rz import END, ROOT, run

HERE = Path("output/moving_interface")
OUT = HERE/"paths"
OUT.mkdir(parents=True, exist_ok=True)
TIMES = np.linspace(0.,END["blast"],169)
TEAL, RUST, VIOLET = db.colors("dark2",3)
INK = "#27313b"


def measure(name):
    """Save positions and the pair of cell clocks at common physical times."""
    advance_cycle = fixed if name=="pinned" else mr.cycle
    folder = "fixed/classic" if name=="pinned" else "classic"
    positions, masks, steps = [], [], []
    time, count = 0., 0

    def sample(mesh, state, limit, bins, native, boundary, advance):
        nonlocal count, time
        fine = None
        path = []

        def take(m, u, h, region):
            nonlocal fine
            new, v = advance(m,u,h,region)
            if region.incoming is not None:
                fine = ~region.active
            else:
                active = region.active if region.active is not None else slice(None)
                path.append((h, m.points[active], new.points[active]))
            return new, v

        result = advance_cycle(mesh,state,limit,bins,native,boundary,take)
        new, _, H, k = result
        assert len(path)==k and abs(sum(p[0] for p in path)-H)<1.e-13
        fast = np.ones(len(state),bool) if fine is None else fine
        elapsed = 0.
        for h, a, b in path:
            while len(positions)<len(TIMES) and TIMES[len(positions)]<=time+elapsed+h+1.e-14:
                s = TIMES[len(positions)]-time
                assert -1.e-13 <= s-elapsed <= h+1.e-13
                x = mesh.points+(s/H)*(new.points-mesh.points)
                x[fast] = a+((s-elapsed)/h)*(b-a)
                positions.append(x)
                masks.append(fast)
                steps.append(count+int(s>elapsed+1.e-14))
            count += 1
            elapsed += h
        time += H
        return result

    with patch.multiple(mr,cycle=sample,PLM_TAPER=0.):
        summary = run("blast",64,"five",OUT,ROOT/"new/output/cylindrical/sphere_8192.npz")
    assert len(positions)==len(TIMES) and time==TIMES[-1] and count==summary["steps"]
    with np.load(OUT/"blast_64_five.npz") as traced, np.load(HERE/folder/"blast_64_five.npz") as baseline:
        for key in ("points","U","clocks"):
            np.testing.assert_array_equal(traced[key],baseline[key])
        np.testing.assert_array_equal(positions[0],baseline["initial_sites"])
        np.testing.assert_allclose(positions[-1],baseline["points"],rtol=0,atol=1.e-13)
    np.savez_compressed(OUT/f"{name}.npz",t=TIMES,x=positions,fast=masks,steps=steps)
    print(name,count,len(positions),flush=True)


def animate():
    tracks = []
    for name in ("pinned","moving"):
        with np.load(OUT/f"{name}.npz") as a:
            tracks.append({k:a[k] for k in a.files})
    np.testing.assert_array_equal(tracks[0]["x"][0],tracks[1]["x"][0])
    target = np.array([1.49,1.75,1.99,2.22])[:,None]*[np.cos(.4), np.sin(.4)]
    markers = cKDTree(tracks[0]["x"][0]).query(target)[1]
    fig, axes = db.subplots(1,2,figsize=(12,5.7),layout="none")
    fig.subplots_adjust(left=.06,right=.986,bottom=.20,top=.88,wspace=.105)
    artists = []
    for ax,name in zip(axes,("Pinned interface","Moving interface")):
        ax.set(xlim=(1.04,2.84),ylim=(.12,1.39),aspect="equal",xlabel=r"$R$")
        ax.set_title(name,loc="left",fontsize=14,pad=10)
        counter = ax.set_title("",loc="right",fontsize=12,pad=10)
        def lines(color,lw):
            return ax.add_collection(LineCollection([],colors=color,linewidths=lw))
        mesh = lines("#a3b2ba",.63)
        cut = lines(TEAL,2.3)
        points = ax.scatter([],[],s=4.4,color=INK,lw=0)
        crowded = ax.scatter([],[],s=13,color=RUST,lw=0,zorder=4)
        paths = lines(VIOLET,2.)
        dots = ax.scatter([],[],s=46,facecolors=VIOLET,edgecolors="white",lw=.8,zorder=5)
        artists.append((mesh,cut,points,crowded,paths,dots,counter))
    axes[0].set_ylabel(r"$z$")
    clock = fig.text(.5,.956,"",ha="center",fontsize=13,color=INK)
    handles = [Line2D([],[],color=TEAL,lw=2.4,label="Timestep boundary"),
               Line2D([],[],color=VIOLET,lw=2,marker="o",ms=6,label="Same four generators"),
               Line2D([],[],color=RUST,ls="",marker="o",ms=5,label=r"Separation $<0.15\,\Delta$")]
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.52,.005),ncol=3,frameon=False,fontsize=11)
    writer = FFMpegWriter(fps=14,codec="libx264",extra_args=["-threads","3","-crf","16","-pix_fmt","yuv420p","-movflags","+faststart"])
    with writer.saving(fig,str(HERE/"figures"/"interface.mp4"),dpi=160):
        for i,t in enumerate(TIMES):
            clock.set_text(f"$t={t:.3f}$")
            for tr, (lines0,lines1,points,near,paths,dots,txt) in zip(tracks,artists):
                x = tr["x"][i]
                mesh = Mesh.sphere(x,5.,128,incremental=True)
                edges = np.stack((mesh.mid-.5*mesh.delta,mesh.mid+.5*mesh.delta),axis=1)
                active = tr["fast"][i]
                show = (mesh.mid[:,0]> .8)&(mesh.mid[:,0]<3.1)&(mesh.mid[:,1]>-.1)&(mesh.mid[:,1]<1.65)
                lines0.set_segments(edges[show])
                lines1.set_segments(edges[show & (active[mesh.i]!=active[mesh.j])])
                points.set_offsets(x)
                near.set_offsets(x[cKDTree(x).query(x,k=2)[0][:,1] < .15*(5./64)])
                paths.set_segments(tr["x"][:i+1,markers,:].transpose(1,0,2))
                dots.set_offsets(x[markers])
                txt.set_text(f'Step {tr["steps"][i]:,}')
            writer.grab_frame()
        for _ in range(14):
            writer.grab_frame()
    plt.close(fig)


if __name__=="__main__":
    for method in ("pinned","moving"):
        measure(method)
    animate()
