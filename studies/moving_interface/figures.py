"""Generate checked PDF and PNG figures from the saved states and measured integrals."""
import csv
from pathlib import Path

import numpy as np
from matplotlib.collections import LineCollection
from scipy.spatial import cKDTree

from movingmesh.cylmesh import Mesh
from movingmesh.visualization.plotting import db, save

HERE = Path("output/moving_interface")
FIG = HERE/"figures"
FIG.mkdir(parents=True, exist_ok=True)
TEAL, RUST, VIOLET = db.colors("dark2", 3)
INK = "#27313b"


def rows(path):
    with (HERE/path).open() as stream:
        return list(csv.DictReader(stream))


def curve(table, case, version, mode, y):
    pairs = sorted((int(r["n"]),float(r[y])) for r in table
                   if (r["case"],r["version"],r["mode"]) == (case,version,mode))
    return np.array(pairs).T


def grid(ax, n, ticks):
    ax.set(xlim=(n[0]/1.12,n[-1]*1.12),xlabel=r"Initial cell widths per radius $N$")
    ax.set_xticks(n,[str(int(k)) for k in n])
    db.format_axis(ax.yaxis,"significant",ticks=ticks,digits=3)
    db.suppress_minor_labels(ax,axis="both")


def interface(table):
    # Both panels use the *same* original limiter, HLLC solver, sites and gas.
    fig, axes = db.subplots(2,2,figsize=(10.6,7.45),height_ratios=(1.,.96),layout="constrained")
    for ax, folder, name in zip(axes[0],("fixed/classic","classic"),("Pinned","Moving")):
        with np.load(HERE/f"{folder}/blast_64_five.npz") as data:
            x = data["points"]
            mesh = Mesh.sphere(x,5.,128,incremental=True)
            np.testing.assert_allclose(mesh.volume,data["volume"],rtol=1.e-11)
        steps = int(rows(f"{folder}/blast_64_five.csv")[0]["steps"])
        near = cKDTree(x).query(x,k=2)[0][:,1] < .15*(5./64)
        edges = np.stack((mesh.mid-.5*mesh.delta,mesh.mid+.5*mesh.delta),axis=1)
        show = ((edges[:,:,0].max(1)>1.06) & (edges[:,:,0].min(1)<2.78) &
                (edges[:,:,1].max(1)>.18) & (edges[:,:,1].min(1)<1.34))
        ax.add_collection(LineCollection(edges[show],colors="#a7b5bd",linewidths=.56))
        ax.scatter(*x[~near].T,s=3.8,color=INK,lw=0)
        if near.any():
            ax.scatter(*x[near].T,s=11,color=RUST,lw=0,zorder=4,label=r"Separation $<0.15\,\Delta$")
        z = np.linspace(.17,1.35,161)
        ax.plot(np.sqrt(4.-z*z),z,ls=(0,(4,3)),lw=1.65,color=VIOLET,label=r"$r=2$")
        ax.set(xlim=(1.06,2.78),ylim=(.18,1.34),aspect="equal",xlabel=r"$R$",ylabel=r"$z$")
        db.context(ax,f"{name} interface, {steps:,} steps",loc="upper left",fontsize=11,color=INK,
                   zorder=6,bbox=dict(facecolor="white",edgecolor="none",alpha=.97,pad=3.5))
        ax.legend(loc="lower left",fontsize=9,frameon=True,facecolor="white",edgecolor="none",framealpha=.97)
    profile, work = axes[1]
    def read(label, mode):
        return np.genfromtxt(HERE/f"profiles/{label}/blast_64_{mode}.csv",names=True,delimiter=",")
    ref = read("classic","global")
    profile.plot(ref["r"],ref["reference"],color=INK,lw=1.55,label="1D reference")
    profile.plot(ref["r"],ref["rho"],color=VIOLET,lw=3.4,label="Global")
    for tag, label, color, ls in (("fixed","Pinned",RUST,"-"),("classic","Moving",TEAL,"--")):
        data = read(tag,"five")
        profile.plot(data["r"],data["rho"],color=color,ls=ls,lw=2.,label=label)
    profile.set(xlim=(2.09,2.86),ylim=(0.,3.56),xlabel=r"Spherical radius $r$",
                ylabel=r"Shell-averaged density $\rho$")
    profile.legend(loc="upper left",fontsize=9.5,frameon=False)
    work.axhline(1.,color=VIOLET,lw=1.7,ls=":",label="Global")
    for key, label, color, marker in (("archive","Pinned",RUST,"o"),("classic","Moving",TEAL,"D")):
        n, y = curve(table,"blast",key,"five","work_fraction")
        work.loglog(n,y,marker=marker,lw=2.,ms=6,color=color,label=label)
    grid(work,n,[.3,.5,1.,2.,3.,5.,8.])
    work.set(ylim=(.27,8.4),ylabel="Active updates / global updates")
    work.legend(loc="upper left",fontsize=9.5,frameon=False)
    save(fig,FIG/"interface")


def convergence(table):
    fig, axes = db.subplots(2,2,figsize=(10.45,7.2),layout="constrained")
    tests = [("sod","Sod shock tube","left state",[.5,1.,2.,3.],(.38,3.7)),
             ("pulse","Outgoing sound pulse","pulse",[4.,10.,20.,50.,100.],(2.6,130.)),
             ("blast","Spherical blast","mass",[.5,1.,2.,3.,5.],(.41,6.7)),
             ("adaptive","Blast with splitting and merging","mass",[.5,1.,2.,3.,5.],(.41,6.7))]
    for ax, (case,title,scale,ticks,limits) in zip(axes.flat,tests):
        for mode,label,color,marker,ls in (("global","Global",VIOLET,"o","-"),("five","Moving",TEAL,"D","--")):
            n, err = curve(table,case,"current",mode,"error_primary")
            ax.loglog(n,100.*err,color=color,label=label,marker=marker,ms=9 if mode=="global" else 5,
                      mfc="white" if mode=="global" else color,mew=1.55,ls=ls,lw=1.8)
        grid(ax,n,ticks)
        ax.set(ylim=limits,ylabel=r"Density $L^1$ error (% of "+scale+")")
        db.context(ax,title,loc="upper right",fontsize=10.5,color=INK,bbox=None)
        ax.legend(loc="lower left",frameon=False,fontsize=9.7)
    save(fig,FIG/"convergence")


def temporal():
    fig, axes = db.subplots(1,2,figsize=(10.8,3.9),layout="constrained")
    for ax,field,label in zip(axes,("all","outer"),("Entire domain","Slow cells at the initial interface")):
        for file, method, color in (("order_classic","Original",RUST),("order","Tapered",TEAL)):
            for ratio, mark, style, clock in (("1","o","-","global"),("5","D","--","5:1")):
                data = [r for r in rows(file+".csv") if r["ratio"]==ratio]
                count, err = np.array([(int(r["steps"]),float(r[field])) for r in data]).T
                ax.loglog(count,err,color=color,marker=mark,mew=1.5,mfc="white" if ratio=="1" else color,
                          ls=style,lw=1.85,ms=6.,label=f"{method}, {clock}")
        ax.loglog(count,.43*err[0]*(count[0]/count)**2,":",lw=1.4,color=INK,label=r"$H^2$")
        ax.set(xlim=(7.2,72.),xlabel=r"Coarse intervals $T/H$",ylabel=r"Temporal error $\sum|\Delta U|/\sum m_0$")
        ax.set_xticks(count,[str(int(k)) for k in count])
        ax.set_ylim((1.4e-9,2.e-6) if field=="all" else (1.3e-8,2.e-5))
        db.suppress_minor_labels(ax,axis="both")
        db.context(ax,label,loc="upper right",fontsize=10.5,color=INK,bbox=None)
    axes[0].legend(loc="lower left",fontsize=9,frameon=False,handlelength=2.15,labelspacing=.2)
    save(fig,FIG/"order")


def coupled():
    fig,(paths,orders) = db.subplots(1,2,figsize=(10.65,4.),layout="constrained")
    data = [r for r in rows("coupled_order.csv") if r["ratio"]=="5"]
    options = [("linear","Constant velocity",RUST,"o"),("history_reset","History reset every 5 intervals",INK,"^"),
               ("history","Velocity history",VIOLET,"s"),("midpoint","Midpoint prediction",TEAL,"D")]
    for i,(key,label,color,marker) in enumerate(options):
        records = [r for r in data if r["method"]==key]
        n,errors = np.array([(int(r["steps"]),float(r["position"])) for r in records]).T
        paths.loglog(n,errors,color=color,marker=marker,ms=6.,lw=1.8,label=label)
        p = [float(records[-1]["p_"+k]) for k in ("position","mass","density")]
        orders.scatter(np.arange(3)+.153*(i-1.5),p,color=color,marker=marker,s=55,zorder=3,label=label)
    paths.set(xlim=(7.2,72.),ylim=(4.e-9,6.e-5),xlabel=r"Coarse intervals $T/H$",
              ylabel="Mean generator position error")
    paths.set_xticks(n,[str(int(k)) for k in n])
    db.suppress_minor_labels(paths,axis="both")
    for p in (1,2):
        orders.axhline(p,ls=":",color=INK,lw=1.3)
    orders.set(xlim=(-.49,2.49),ylim=(.36,2.14),ylabel="Order from 32 to 64 intervals",
               xlabel="Quantity on the 5:1 hierarchy")
    orders.set_xticks(range(3),["Position","Cell mass","Density"])
    orders.set_yticks([.5,.75,1.,1.25,1.5,1.75,2.])
    orders.legend(loc="lower left",fontsize=9.35,ncol=2,frameon=False,handletextpad=.22,
                  borderaxespad=.25,columnspacing=.45)
    save(fig,FIG/"coupled")


def split():
    """One nearly identical parent and the two choices of daughter sites, at actual scale."""
    fig,axes = db.subplots(1,3,figsize=(11.6,3.85),layout="constrained")
    folder = HERE/"axis/vertices"
    for ax,rec in zip(axes[:2],rows("axis/vertices/shapes_global.csv")):
        points = np.loadtxt(folder/(rec["mode"]+"_208.csv"),skiprows=1,delimiter=",")
        a,b = points,np.roll(points,-1,axis=0)
        # Compute the centroid weighted by cylindrical ring volume.
        origin = points.mean(axis=0)
        tri = np.stack((np.broadcast_to(origin,a.shape),a,b),axis=1)
        area = abs((a[:,0]-origin[0])*(b[:,1]-origin[1])-(b[:,0]-origin[0])*(a[:,1]-origin[1]))
        sums = tri.sum(axis=1)
        second = (tri[:,:,0,None]*tri).sum(axis=1)+sums*sums[:,:1]
        center = (area@second)/(4*(area@sums[:,0]))
        normal = (b-a)[:,::-1]*[1.,-1.]
        radius = np.min(abs(((center-a)*normal).sum(axis=1))/np.linalg.norm(normal,axis=1))
        ax.fill(*a.T,color="#f0f3f4",ec=INK,lw=1.5)
        ax.scatter(*a.T,s=22,color=INK,zorder=3)
        for key,color,label in (("vertices",RUST,"Equal vertex weights"),("area",TEAL,"Uniform area")):
            theta = np.deg2rad(float(rec[key]))
            d = np.array([np.cos(theta),np.sin(theta)])*.5*radius
            line = np.vstack((center-d,center+d))
            ax.plot(*line.T,marker="o",ms=6.,lw=2.,color=color,label=label)
        ax.set(xlim=(.55,.89),ylim=(-.285,.056),aspect="equal",xlabel=r"$R$",ylabel=r"$z$")
        name = "Compiled" if rec["mode"]=="global" else "JAX"
        db.context(ax,f'{name}, {rec["vertex_count"]} vertices',loc="upper center",fontsize=10.4,
                   color=INK,bbox=None)
        ax.set_xticks([.6,.7,.8])
        ax.set_yticks([-.2,-.1,0.])
        if len(a)==6:
            ax.annotate("Tiny edge",xy=(.60235,0.),xytext=(.653,-.051),color=INK,
                        arrowprops=dict(arrowstyle="->",color=INK,lw=1.),fontsize=9)
    axes[1].legend(loc="lower center",fontsize=9.,frameon=False,labelspacing=.2)
    ax=axes[2]
    for mode,label,color,shape in (("global","Global",VIOLET,"o"),("five","Hierarchy",TEAL,"D")):
        series = [r for r in rows(f"backends/trace/states_{mode}.csv") if r["backend"]=="jax"
                  and int(r["step"])>=35]
        ax.semilogy([int(r["step"]) for r in series],[float(r["separation"]) for r in series],
                    lw=1.8,label=label,color=color,marker=shape,ms=3.2)
    ax.axvline(55,ls=":",lw=1.25,color=INK)
    ax.set(xlabel="Short steps",ylabel="Maximum nearest-site distance",xlim=(32,101),ylim=(1.e-8,.27))
    ax.set_xticks([35,55,75,95])
    ax.legend(loc="lower right",frameon=False,fontsize=9.8)
    db.suppress_minor_labels(ax,axis="both")
    save(fig,FIG/"split")


def replay():
    fig,axes = db.subplots(2,2,figsize=(10.8,6.55),layout="constrained")
    x = np.arange(3)
    for (i,j),ax in np.ndenumerate(axes):
        quantity = ("density","velocity")[i]
        table = rows("axis/actions/summary_"+("0","0.5")[j]+".csv")
        a,b = [[r for r in table if r["source"]==clock] for clock in ("global","five")]
        before,g,h = [np.array([100.*float(r[tag+quantity]) for r in items])
                      for items,tag in ((a,"before_"),(a,"after_"),(b,"after_"))]
        ax.vlines(x,np.minimum.reduce([before,g,h]),np.maximum.reduce([before,g,h]),color="#bfc8cf",lw=2.)
        ax.scatter(x,before,s=48,color=RUST,marker="o",zorder=4,label="Independent choices")
        ax.scatter(x-.05,g,s=37,color=VIOLET,marker="s",zorder=4,label="Replay global")
        ax.scatter(x+.05,h,s=39,color=TEAL,marker="D",zorder=4,label="Replay hierarchy")
        ax.set_yscale("log")
        ax.set_xlim(-.55,2.55)
        ax.set_xticks(x,["32","64","128"])
        ax.set(xlabel=r"Initial cell widths per radius $N$",
               ylabel=quantity.capitalize()+" difference between clocks (%)")
        ax.set_ylim((1.e-5,4.) if quantity=="density" else (1.e-4,40.))
        label = ("Regular times","Half interval earlier")[j]
        ax.text(.5,.97,label,transform=ax.transAxes,ha="center",va="top",fontsize=10.4,color=INK)
        db.suppress_minor_labels(ax,axis="both")
    axes[0,0].legend(loc="lower center",frameon=False,fontsize=8.8,ncol=3,handletextpad=.1,
                     columnspacing=.35,borderaxespad=.26)
    save(fig,FIG/"replay")


def controls():
    fig, (remap,rot) = db.subplots(1,2,figsize=(10.8,4.),layout="constrained")
    n = np.array([64,128,256])
    records = [rows(f"cadence/matched_{k}.csv")[0] for k in n]
    for key, label, color, marker in (("original_density","Every five steps",RUST,"o"),
                                      ("matched_density","Same physical times",TEAL,"D")):
        remap.loglog(n,[100.*float(r[key]) for r in records],label=label,
                     color=color,marker=marker,ms=6,lw=2.)
    grid(remap,n,[.002,.005,.01,.02,.05,.1,.2,.5,1.])
    remap.set(ylim=(.0013,1.25),ylabel=r"Density difference between clocks (%)")
    db.context(remap,"Adaptive blast",loc="upper right",fontsize=10.5,color=INK,bbox=None)
    remap.legend(loc="lower left",fontsize=9.5,frameon=False)
    n = np.array([16,32,64,128])
    data = [[rows(f"rotation/reflecting/equilibrium_{k}_{mode}.csv")[0] for mode in ("global","five")] for k in n]
    h = np.array([[float(r["height_drift"]) for r in pair] for pair in data])
    s = np.array([[float(r["support_drift"]) for r in pair] for pair in data])
    for y,label,c,marker in ((abs(h[:,0]),"Global height drift",INK,"o"),
                             (abs(h[:,0]-h[:,1]),"Height difference",TEAL,"D"),
                             (abs(s[:,0]-s[:,1]),"Support difference",VIOLET,"s")):
        rot.loglog(n,y,marker=marker,color=c,ms=5.7,lw=1.9,label=label)
    rot.set(xlim=(14.,144.),ylim=(3.e-10,.015),xlabel=r"Initial cell widths per radius $N$",
            ylabel="Absolute change in dimensionless diagnostics")
    rot.set_xticks(n,[str(k) for k in n])
    db.suppress_minor_labels(rot,axis="both")
    db.context(rot,"Rotating equilibrium",loc="upper right",fontsize=10.5,color=INK,bbox=None)
    rot.legend(loc="lower left",fontsize=9.,frameon=False,labelspacing=.23)
    save(fig,FIG/"controls")


if __name__ == "__main__":
    table = rows("results.csv")
    interface(table)
    convergence(table)
    temporal()
    coupled()
    split()
    replay()
    controls()
