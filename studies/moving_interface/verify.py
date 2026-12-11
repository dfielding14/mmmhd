"""Recheck saved solutions and their summary tables without advancing any gas."""
import csv
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from movingmesh.benchmarks.validate_cylindrical import audit
from movingmesh.benchmarks.validate_fast_rz import END, ROOT, contact_mass, sod_average
from movingmesh.cylmesh import Mesh

D = Path("output/moving_interface")


def read(path):
    with (D/path).open() as stream:
        return list(csv.DictReader(stream))


def same(a,b,keys):
    with np.load(D/a) as x, np.load(D/b) as y:
        for k in keys:
            np.testing.assert_array_equal(x[k],y[k])


def hydro():
    results = read("results.csv")
    data = {(r["case"],int(r["n"]),r["mode"]):r for r in results if r["version"]=="current"}
    assert len(data)==60
    for case in ("blast","adaptive","pulse","uniform","contact","sod"):
        blast = case in ("blast","adaptive")
        for n in (16,32,64,128,256) if blast else (16,32,64,128):
            path = f"rz/{case}_{n}_"
            for mode in ("global","five","two") if blast and n<256 else ("global","five"):
                r = data[case,n,mode]
                assert float(r["t"])==END[case] and float(r["plm_taper"])==.125
                assert float(r["budget"]) < 1.e-11 and float(r["min_p"])>0. and float(r["heat"])==0.
                if mode=="five":
                    assert float(r["grouped"])>.5 and float(r["work_fraction"])<1.
                same(path+mode+".npz",path+"global.npz",["initial_U","initial_sites"])
                with np.load(D/(path+mode+".npz")) as gas:
                    U, V, q = gas["U"],gas["volume"],gas["q"]
                    assert U.dtype==np.float64 and np.isfinite(U).all() and np.all(q[:,[0,4]]>0)
                    np.testing.assert_allclose(U[:,0],V*q[:,0],rtol=2.e-14)
                    initial = gas["initial_U"][:,[0,2,4]].sum(axis=0)
                    delta = U[:,[0,2,4]].sum(axis=0)+gas["transfer"]-initial
                    assert np.max(abs(delta)/np.maximum(1.,abs(initial))) < 1.e-11
                    assert gas["clocks"]@np.arange(6)==int(r["steps"])
                    assert gas["clocks"].sum()==int(r["syncs"])
                    if blast:
                        assert int(r["close_sites"])==0 and int(r["retries"])==0
                        if case=="adaptive": assert min(int(r["splits"]),int(r["merges"]))>0
                        np.testing.assert_allclose(float(r["error_primary"]),float(r["L1_8192"]))
                    if case=="uniform": assert abs(q-[1.,0.,0.,.25,.6]).max()<1.e-11
                    if case in ("contact","sod"):
                        m = Mesh.sphere(gas["points"],5.,128,incremental=True)
                        if case=="contact":
                            excess = contact_mass(m, END[case])
                            err = abs(U[:,0]-V-excess).sum()/excess.sum()
                            assert max(float(r["velocity_error"]),float(r["pressure_error"]))<1.e-10
                            if mode=="five": assert int(r["contact_pairs"])>0
                        else:
                            R,z = m.centroid.T
                            use = (R<1.) & (z>=0.) & (z<3.5)
                            err = np.average(abs(q[use,0]-sod_average(m,END[case])[use]),weights=V[use])
                        np.testing.assert_allclose(err,float(r["error_primary"]),rtol=1.e-11)
    print("60 hydro runs, identical paired initial states. Maximum budget residual",max(float(r["budget"]) for r in data.values()))
    return data


def controls(data):
    for n in (32,64,128):
        f = f"blast_{n}_five.npz"
        same("fixed/classic/"+f, ROOT.resolve()/"rz"/f, ["points","U","clocks"])
    for n in (16,32,64):
        for case in ("sod","blast"):
            rows = read(f"forced/{case}_{n}.csv")
            assert [r["clock"] for r in rows]==["long","short","mixed"]
            assert len({r["intervals"] for r in rows})==1
            for r in rows:
                assert float(r["cfl"])<=1.+1.e-12 and float(r["budget"])<1.e-11
                same(f'forced/{case}_{n}_{r["clock"]}.npz',f"forced/{case}_{n}_long.npz",["initial_sites","initial_U"])
            assert int(rows[-1]["cut_changes"])>0
            assert int(rows[-1]["straddling_pairs" if case=="sod" else "pressure_jumps"])>0
        for mode in ("replayed","half"):
            same(f"replay/blast_{n}_{mode}.npz",f"rz/blast_{n}_five.npz",["points"])
    for r in read("free_stream.csv"):
        assert int(r["changes"])>0
        assert float(r["peak"])<(1.e-12 if r["mode"]=="both" else 1.e-3)
        if r["mode"]=="volume": assert float(r["peak"])>1.e-5
    for r in read("order.csv"):
        if int(r["steps"])==64:
            assert min(float(r[k]) for k in ("p_all","p_inner","p_outer","p_density"))>1.85
            assert float(r["ref_all"])<.02*float(r["all"])
    assert all(float(r["p_all"])>1.9 for r in read("sensitivity/summary.csv"))
    for r in read("radial/summary.csv"):
        original = data[r["case"],int(r["n"]),r["mode"]]
        np.testing.assert_allclose(float(r["L1_8192"]),float(original["error_primary"]),rtol=2.e-12)
    assert len(read("overlap.csv"))==22
    assert max(float(r["volume_error"]) for r in read("overlap.csv"))<1.e-11
    for n in (64,128,256):
        cadence = read(f"cadence/matched_{n}.csv")[0]
        assert float(cadence["matched_density"])<float(cadence["original_density"])
        assert int(cadence["events"]) == len(np.loadtxt(D/f"cadence/times_{n}.txt"))
        same(f"cadence/adaptive_{n}_five.npz",f"rz/adaptive_{n}_five.npz",["points","U","clocks"])
    for name,folder in (("moving","classic"),("pinned","fixed/classic")):
        with np.load(D/f"paths/{name}.npz") as a, np.load(D/f"{folder}/blast_64_five.npz") as b:
            np.testing.assert_array_equal(a["x"][0],b["initial_sites"])
            np.testing.assert_allclose(a["x"][-1],b["points"],atol=1.e-13,rtol=0)
            r = np.linalg.norm(a["x"][0],axis=1)
            ids = (1.95<=r)&(r<=2.15)
            dr = np.linalg.norm(a["x"][-1]-a["x"][0],axis=1)
            near = cKDTree(b["points"]).query(b["points"],k=2)[0][:,1]<.15*5./64
            print(name,ids.sum(),"generators in the initial annulus, median shift",np.median(dr[ids]),"close sites",near.sum())
    print("Checked controls, reference projection, overlap, time order, remap cadence and trajectories.")


def other_cases():
    div = []
    for case in ("magblast","torsion"):
        for n in (16,32):
            for mode in ("jax","ref"):
                path = f"ct/{case}_{n}_{mode}"
                r = read(path+".csv")[0]
                assert int(r["steps"])==int(r["syncs"])
                assert float(r["budget"])<1.e-11
                with np.load(D/(path+".npz")) as d:
                    independent = audit(d)
                    div += [independent,float(r["divB"])]
                    np.testing.assert_allclose(independent,float(r["independent"]),atol=1.e-32)
    assert max(div)<64*np.finfo(float).eps
    print("Eight single-clock CT runs. Peak normalized flux imbalance",max(div))
    flags = read("rotation/trace/locations.csv")
    assert all(r["cut"]=="0" and r["wall"]=="1" for r in flags)
    for n in (16,32,64,128):
        for mode in ("global","five"):
            path = f"equilibrium_{n}_{mode}"
            old = read("rotation/"+path+".csv")[0]
            wall = read("rotation/reflecting/"+path+".csv")[0]
            assert sum(int(r["n"])==n and r["mode"]==mode for r in flags)==int(old["hlle"])
            same("rotation/"+path+".npz","rotation/trace/"+path+".npz",["points","U"])
            same("rotation/"+path+".npz","rotation/reflecting/"+path+".npz",["initial_sites","initial_U"])
            if n>=32: assert int(wall["hlle"])==int(wall["retries"])==0
            assert max(float(a["budget"]) for a in (old,wall))<1.e-11
    print("16 rotating equilibria. Flagged cell updates with imposed pressure",len(flags))


def backends(data):
    runs = read("backends/summary.csv")
    assert len(runs)==20
    for row in runs:
        case,mode,n = row["case"],row["mode"],int(row["n"])
        actual = "jax-five" if mode=="five" else "jax"
        left,right = f"rz/{case}_{n}_{mode}.npz",f"backends/{case}_{n}_{actual}.npz"
        same(left,right,["initial_U","initial_sites","clocks"])
        assert row["same_clocks"]=="True" and float(row["budget"])<1.e-11
        with np.load(D/right) as a:
            assert a["U"].dtype==np.float64 and np.all(a["q"][:,[0,4]]>0.)
            assert int(row["steps"])==int(data[case,n,mode]["steps"])
            assert a["clocks"]@np.arange(6)==int(row["steps"])
        assert float(row["volume_error"])<1.e-11
    for mode in ("global","five"):
        rates = read(f"backends/trace/rates_{mode}.csv")
        assert len(rates)==(192 if mode=="global" else 256)
        assert max(float(r["absolute"]) for r in rates)<1.e-12
        before,after = [r for r in read(f"backends/trace/states_{mode}.csv")
                        if r["step"]=="55" and r["backend"]=="jax"]
        assert float(before["separation"])<1.e-4 and float(after["separation"])>.02
        a,b = read(f"axis/vertices/shapes_{mode}.csv")
        assert sorted(int(r["vertex_count"]) for r in (a,b))==[5,6]
        def angle(column):
            return abs((float(a[column])-float(b[column])+90.)%180.-90.)
        assert angle("vertices")>25. and angle("area")<.01 and angle("perimeter")<.01
    count = 0
    for n in (16,32,64,128):
        rows = read(f"axis/summary_{n}.csv")
        assert len(rows)==(10 if n==32 else 6)
        for row in rows:
            directory = 'axis/'+row["split"]+f"/adaptive_{n}_"
            left,right = (directory+row[k+"_mode"]+".npz" for k in ("compiled","jax"))
            same(left,right,["initial_sites","initial_U"])
            assert float(row["volume_error"])<1.e-11
            assert max(float(row[k+"_budget"]) for k in ("compiled","jax"))<1.e-11
            if row["split"]=="area55":
                assert float(row["gap55"])<1.e-4 and float(row["velocity"])<2.e-4
            if row["split"]=="one55":
                assert float(row["gap55"])<1.e-4
            count += 1
        if n==16:
            continue
        controls = read(f"axis/controls_{n}.csv")
        assert len(controls)==3
        for r in controls:
            root = 'axis/'+r["rule"]+"/"
            path = f'adaptive_{n}_five.npz'
            same(root+path,root+"cadence/"+path,["U","points","clocks","transfer"])
            assert float(r["budget"])<1.e-11 and float(r["matched_volume_error"])<1.e-11
            if r["rule"]=="vertices" and n>=64:
                same(root+f"cadence/adaptive_{n}_matched.npz",f"cadence/adaptive_{n}_matched.npz",["U","points"])
    print("20 JAX controls, 448 same-state rate comparisons and",count,"paired split tests.")


def schedules():
    from compare import differences
    for phase in (0.,.5):
        replay = read(f"axis/actions/summary_{phase:g}.csv")
        assert len(replay)==6
        for n in (32,64,128):
            count = 5*n//8
            expected = (np.arange(1,count)-phase)*(END["adaptive"]/count)
            rows = read(f"axis/schedule/summary_{n}_{phase:g}.csv")
            assert {r["rule"] for r in rows}=={"vertices","area","perimeter"}
            base = f"axis/schedule/vertices_{phase:g}/adaptive_{n}_"
            def check(path,steps=None):
                same(path,base+"global.npz",["initial_sites","initial_U"])
                with np.load(D/path) as a:
                    np.testing.assert_array_equal(a["events"],expected)
                    assert a["clocks"].sum()>=count
                    if steps is not None:
                        assert a["clocks"]@np.arange(6)==steps
                    assert np.all(a["q"][:,[0,4]]>0.)
                    start = a["initial_U"][:,[0,2,4]].sum(axis=0)
                    delta = a["U"][:,[0,2,4]].sum(axis=0)+a["transfer"]-start
                    assert np.max(abs(delta)/np.maximum(abs(start),1.))<1.e-11
            for row in rows:
                assert int(row["events"])==count-1 and float(row["volume_error"])<1.e-11
                for mode in ("global","five"):
                    file = f'axis/schedule/{row["rule"]}_{phase:g}/adaptive_{n}_{mode}.npz'
                    check(file,int(row[mode+"_steps"]))
            normal = next(r for r in rows if r["rule"]=="vertices")
            for r in replay:
                if int(r["n"])!=n:
                    continue
                source = r["source"]
                target = "five" if source=="global" else "global"
                path = f"axis/actions/{source}/schedule/vertices_{phase:g}/adaptive_{n}_"
                same(path+source+".npz",base+source+".npz",["points","U","events","clocks"])
                file = path+target+".npz"
                with np.load(D/file) as a,np.load(D/(path+source+".npz")) as b:
                    assert a["U"].shape==b["U"].shape
                    assert (a["clocks"][5]>0)==(target=="five")
                check(file)
                delta = differences(D/(path+"global.npz"),D/(path+"five.npz"))
                for key in ("density","velocity"):
                    np.testing.assert_allclose(float(r["before_"+key]),float(normal[key]))
                    np.testing.assert_allclose(float(r["after_"+key]),delta[key],rtol=1.e-11,atol=1.e-15)
                assert float(r["after_volume_error"])<1.e-11 and float(r["budget"])<1.e-11
    print("36 runs on independently set schedules and 12 two-clock remap replays.")


def trajectories():
    data = read("coupled_order.csv")
    assert len(data)==32
    for ratio in ("1","5"):
        for method in ("linear","midpoint","history","history_reset"):
            runs = [r for r in data if r["ratio"]==ratio and r["method"]==method]
            assert [int(r["steps"]) for r in runs]==[8,16,32,64]
            assert all(float(r["budget"])<1.e-12 and float(r["cfl"])<=1. for r in runs)
            for key in ("position","density","pressure","mass"):
                errors = np.array([float(r[key]) for r in runs])
                assert float(runs[-1]["ref_"+key])<.002*errors[-1]
                np.testing.assert_allclose(np.log2(errors[:-1]/errors[1:]),
                                           [float(r["p_"+key]) for r in runs[1:]])
                if method in ("midpoint","history"): assert float(runs[-1]["p_"+key])>1.9
    drift = read("drift/summary.csv")
    inventory = {(r["method"],r["case"],r["mode"],int(r["n"])) for r in drift}
    assert len(drift)==90 and inventory=={
        (method,case,mode,n) for method in ("linear","midpoint","history")
        for case in ("blast","adaptive","pulse","sod","contact")
        for mode in ("global","five") for n in (16,32,64)}
    for r in drift:
        name = f'{r["case"]}_{r["n"]}_{r["mode"]}.npz'
        path = f'drift/{r["method"]}/{name}'
        same(path,"rz/"+name,["initial_U","initial_sites"])
        assert float(r["budget"])<1.e-11 and float(r["heat"])==0. and float(r["min_p"])>0.
        assert float(r["t"])==END[r["case"]]
        with np.load(D/path) as d:
            assert np.isfinite(d["U"]).all() and d["clocks"]@np.arange(6)==int(r["steps"])
            initial = d["initial_U"][:,[0,2,4]].sum(axis=0)
            delta = d["U"][:,[0,2,4]].sum(axis=0)+d["transfer"]-initial
            assert np.max(abs(delta)/np.maximum(1.,abs(initial)))<1.e-11
    spatial = read("drift/overlap.csv")
    assert len(spatial)==15 and max(float(r["volume_error"]) for r in spatial)<1.e-11
    times,medians = read("drift/timing.csv"),read("drift/medians.csv")
    assert len(times)==36 and len(medians)==9
    for row in medians:
        values = [float(t["seconds"]) for t in times if int(t["trial"])>0
                  and all(t[k]==row[k] for k in ("case","n","method","mode"))]
        assert len(values)==3
        np.testing.assert_allclose(np.median(values),float(row["median"]))
        path = f'{row["method"]}/{row["case"]}_{row["n"]}_{row["mode"]}.npz'
        same("drift/timed/"+path,"drift/"+path,["points","U","clocks","transfer"])
    print("32 coupled time refinements, 90 trajectories and 36 sequential prediction trials.")


def timings():
    data = read("timing/times.csv")
    assert len(data)==40
    for r in read("timing/summary.csv"):
        for mode in ("global","five"):
            samples = [float(t["seconds"]) for t in data if t["n"]==r["n"] and t["case"]==r["case"]
                       and t["mode"]==mode and int(t["trial"])>0]
            assert len(samples)==3
            np.testing.assert_allclose(np.median(samples),float(r[mode+"_s"]))
            path = f'{r["case"]}_{r["n"]}_{mode}.npz'
            same("timing/"+path,"rz/"+path,["points","U","clocks","initial_U"])
    print("40 sequential timing runs, 10 warmups excluded. All checks passed.")


if __name__=="__main__":
    data = hydro()
    controls(data)
    other_cases()
    trajectories()
    backends(data)
    schedules()
    timings()
