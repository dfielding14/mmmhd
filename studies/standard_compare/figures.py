"""Draw the source-free comparisons with the project's checked dbfplot exports."""
import csv
import sys

import numpy as np
from matplotlib.collections import LineCollection
from scipy.spatial import cKDTree

from movingmesh.cylmesh import Mesh
from movingmesh.visualization.plotting import db, save
from movingmesh.benchmarks.validate_fast_rz import ROOT

TEAL, RUST, VIOLET = db.colors("dark2", 3)
INK = "#27313b"
FIG = ROOT/"figures"
FIG.mkdir(parents=True, exist_ok=True)
PLANAR = ROOT/"new/output/mhd_benchmarks/planar"


def table(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def read(path):
    return np.atleast_1d(np.genfromtxt(path, names=True, delimiter=",", dtype=None, encoding="utf8"))


def crowding():
    fig, axes = db.subplots(2, 2, figsize=(10.4, 7.25), height_ratios=(1., .93), layout="constrained")
    for ax, mode, text in zip(axes[0], ("global", "five"), ("Global", "Hierarchical")):
        with np.load(ROOT/f"rz/blast_64_{mode}.npz") as d:
            x = d["points"]
            m = Mesh.sphere(x, 5., 128, incremental=True)
            np.testing.assert_allclose(m.volume,d["volume"],rtol=1.e-11)
        # Draw genuine cell boundaries. The dots are generators, distinct from centroids.
        near = cKDTree(x).query(x,k=2)[0][:,1] < .15*(5/64)
        edges = np.stack((m.mid-.5*m.delta,m.mid+.5*m.delta),axis=1)
        visible = ((edges[:,:,0].max(1)>1.06) & (edges[:,:,0].min(1)<2.78) &
                   (edges[:,:,1].max(1)>.18) & (edges[:,:,1].min(1)<1.34))
        ax.add_collection(LineCollection(edges[visible],colors="#abb7bf",linewidths=.48))
        ax.scatter(*x[~near].T, s=3.3, color=INK, lw=0)
        if near.any():
            ax.scatter(*x[near].T, s=10, color=RUST, lw=0, zorder=4, label=r"$d_{\rm min}<0.15\,\Delta$")
        z = np.linspace(.17,1.35,161)
        ax.plot(np.sqrt(4.-z*z),z,ls=(0,(4,3)),lw=1.5,color=VIOLET,label=r"$r=2$")
        ax.set(xlim=(1.06,2.78),ylim=(.18,1.34),aspect="equal",xlabel=r"$R$",ylabel=r"$z$")
        ax.legend(loc="lower left",fontsize=9,frameon=True,facecolor="white",edgecolor="none",framealpha=.96)
        db.context(ax,text,loc="upper left",fontsize=11,color=INK,zorder=8,
                   bbox=dict(facecolor="white",edgecolor="none",alpha=.96,pad=3))
    density, dt = axes[1]
    ref = read(ROOT/"profiles/blast_64_global.csv")
    density.plot(ref["r"],ref["reference"],color=INK,lw=1.4,label="1D reference")
    for name, color, label, style in (("blast_64_global",TEAL,"Global","-"),
                                      ("blast_64_five",RUST,"Hierarchical","--"),
                                      ("adaptive_64_five",VIOLET,"Hierarchical, split/merge",":")):
        s = read(ROOT/f"limits/{name}_limits.csv")
        select = s["limit"]!="cap"
        dt.plot(s["t"][select],1.e3*s["dt"][select],color=color,lw=1.6,ls=style,label=label)
        if not name.startswith("adaptive"):
            p = read(ROOT/f"profiles/{name}.csv")
            density.plot(p["r"],p["rho"],color=color,lw=2,ls=style,label=label)
    density.set(xlabel=r"Spherical radius $r$",ylabel=r"Shell-averaged density $\rho$",xlim=(2.09,2.86),ylim=(0.,3.56))
    density.legend(loc="upper left",frameon=False,fontsize=9.5)
    dt.set(xlim=(0.,.7),yscale="log",ylim=(.007,7.8),xlabel=r"Time $t$",ylabel=r"CFL timestep $10^3\,\Delta t$")
    db.format_axis(dt.yaxis,"significant",ticks=[.01,.03,.1,.3,1.,3.],digits=2)
    db.suppress_minor_labels(dt,axis="y")
    dt.legend(loc="lower left",frameon=False,fontsize=9.5)
    save(fig,FIG/"interface")


def convergence():
    rows = table(ROOT/"rz_cases.csv")
    projected = table(ROOT/"profiles/summary.csv")
    far = table(ROOT/"far/summary.csv")
    fig, axes = db.subplots(2,2,figsize=(10.5,7.15),layout="constrained")
    names = ("Sod shock tube", "Outgoing sound pulse", "Adiabatic blast", "Blast with splitting and merging")
    series = [("global","Global",TEAL,"o","-"), ("five","Hierarchical",RUST,"D","--")]
    for ax, case, title in zip(axes.flat,("sod","pulse","blast","adaptive"),names):
        use = rows if case in ("sod","pulse") else projected
        key = "error" if use is rows else "L1_8192"
        curves = series.copy()
        if use is projected:
            curves.append(("farfive",r"Hierarchical, $r_{\rm cut}=4$",VIOLET,"+","none"))
            curves.append(("ref","Reference solver",INK,"x","none"))
        for mode,legend,color,marker,style in curves:
            source = far if mode=="farfive" else use
            xy = sorted((int(r["n"]),100*float(r[key])) for r in source if r["case"]==case and r["mode"]==mode)
            n,y = np.array(xy).T
            size = {"global":9, "five":5, "farfive":12, "ref":5}[mode]
            ax.loglog(n,y,label=legend,ls=style,color=color,lw=1.9,marker=marker,ms=size,
                      mew=1.5,mfc="white" if mode=="global" else color)
        ticks = dict(sod=[.5,1.,2.,3.],pulse=[4.,10.,20.,50.,100.],
                     blast=[1.,1.5,2.,3.,4.,5.],adaptive=[1.,1.5,2.,3.,4.,5.])
        limits = dict(sod=(.38,3.6),pulse=(2.6,130.),blast=(.9,6.4),adaptive=(.9,6.4))
        ax.set(xlim=(14.3,144.),ylim=limits[case],xlabel=r"Cell widths per radius $N$")
        ax.set_xticks([16,32,64,128],["16","32","64","128"])
        db.suppress_minor_labels(ax,axis="both")
        db.format_axis(ax.yaxis,"significant",digits=3,ticks=ticks[case])
        units = dict(sod=r"left state",pulse="pulse",blast="mass",adaptive="mass")
        ax.set_ylabel(r"Density $L^1$ error (% of "+units[case]+")")
        db.context(ax,title,loc="upper right",fontsize=10.5,color=INK,bbox=None)
        ax.legend(loc="lower left",frameon=False,fontsize=9.2,handlelength=2.1)
    save(fig, FIG/"convergence")


def mhd():
    import cmasher as cmr
    from movingmesh.visualization.plotting import map_label

    fig, ((view,wave),(tube,closure)) = db.subplots(2,2,figsize=(10.55,7.15),
                                                   height_ratios=(1.13,1.),layout="constrained")
    n = 192 if (PLANAR/"vortex_192.npz").exists() else 96
    with np.load(PLANAR/f"vortex_{n}.npz") as data:
        a = (np.arange(768)+.5)/768
        pixels = np.stack(np.meshgrid(a,a),axis=-1)
        cell = cKDTree(data["points"],boxsize=1.).query(pixels)[1]
        field = np.linalg.norm(data["q"][:,5:],axis=1)[cell]
        im = view.imshow(field,origin="lower",extent=(0,1,0,1),interpolation="nearest",cmap=cmr.ember,vmin=0.)
    view.set(xticks=[0.,.5,1.],yticks=[0.,.5,1.],xlabel=r"$x$",ylabel=r"$y$")
    map_label(view,rf"Orszag–Tang   ${n}^2$   $t=0.5$")
    db.colorbar(im,layout_axes=view,fraction=.05,pad=.04,label=r"Field strength $|\mathbf{B}|$")
    for case, color, label, marker in (("fast",TEAL,"Fast wave","o"),("alfven",VIOLET,"Alfvén wave","s")):
        sizes = [12,24,48,96]
        errors = []
        for size in sizes:
            with np.load(PLANAR/f"{case}_{size}.npz") as d:
                errors.append(d["errors"].max())
        wave.loglog(sizes,errors,color=color,marker=marker,lw=1.7,label=label)
    guide, _ = db.powerlaw(wave,-2,anchor=(12,.073),xlim=(12.,96.),color=INK,lw=1.2)
    guide.set_label(r"$N^{-2}$")
    wave.set(xlim=(10.,113.),ylim=(.0008,.34),xlabel=r"Cells per side $N$",
             ylabel=r"Largest $L^1$ error / amplitude")
    wave.set_xticks(sizes,[str(s) for s in sizes])
    db.suppress_minor_labels(wave,axis="both")
    db.format_axis(wave.yaxis,"significant",digits=2,ticks=[.001,.003,.01,.03,.1,.3])
    wave.legend(loc="upper right",frameon=False,fontsize=9.5)
    with np.load(PLANAR/"brio_128.npz") as d, np.load(PLANAR/"reference_16384.npz") as ref:
        x = 2*(d["centroid"][:,0]%1-.5)
        keep = x>=0.
        tube.plot(ref["x"],ref["q"][4],color=INK,lw=1.55,label="1D reference")
        tube.scatter(x[keep],d["q"][keep,6],color=RUST,s=9,alpha=.55,lw=0,
                     label=r"Moving CT, $128\times32$",rasterized=True)
    tube.set(xlim=(0.,1.),ylim=(-1.22,1.27),xlabel=r"Brio–Wu position at $t=0.1$",
             ylabel=r"Transverse field $B_y$")
    tube.legend(loc="lower left",frameon=False,fontsize=9.3)
    groups = {}
    for name in ("benchmarks.csv","fine.csv","blasts/blasts.csv"):
        if not (PLANAR/name).is_file():
            continue
        for r in table(PLANAR/name):
            groups[r["case"]] = max(groups.get(r["case"],0.),float(r["peak_rel_divB"]))
    extra = table(ROOT/"new/output/rj/rj.csv")
    groups["rj"] = max(float(r["peak_rel_divB"]) for r in extra)
    for case in ("torsion","magblast"):
        groups[case] = max(float(r["divB"]) for r in table(ROOT/"rz_cases.csv") if r["case"]==case)
    labels = dict(fast="Fast",alfven="Alfvén",brio="Brio–Wu",rj="Ryu–Jones",loop="Loop",
                  rotor="Rotor",vortex="Orszag–Tang",blast="Blast",torsion=r"$R$–$z$ torsion",magblast=r"$R$–$z$ blast")
    x = [groups[k]/np.finfo(float).eps for k in labels]
    y = np.arange(len(x))[::-1]
    closure.hlines(y,0.,x,color="#bec8d1",lw=1.25)
    closure.scatter(x[:-2],y[:-2],color=TEAL,s=26,zorder=3)
    closure.scatter(x[-2:],y[-2:],color=RUST,marker="D",s=25,zorder=3)
    closure.axvline(1.,color=INK,lw=1.,ls="--")
    closure.set_yticks(y,list(labels.values()),fontsize=9)
    closure.set(ylabel="CT problem",xlim=(0.,1.08),ylim=(-.65,len(x)-.35),xlabel=r"Peak relative flux imbalance / $\epsilon_{\rm mach}$")
    save(fig,FIG/"mhd")


if __name__ == "__main__":
    for name in sys.argv[1:]:
        {"crowding":crowding,"convergence":convergence,"mhd":mhd}[name]()
