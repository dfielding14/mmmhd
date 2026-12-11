"""Recheck saved arrays, independent CT flux sums, histories, and paired initial states."""
import csv
from hashlib import sha256
from itertools import product
from pathlib import Path
import tarfile

import numpy as np

from movingmesh.benchmarks.validate_cylindrical import audit as cylindrical_flux
from movingmesh.benchmarks.validate_fast_rz import CT, END, ROOT
from movingmesh.benchmarks.validate_mhd import audit as planar_flux

base = ROOT/"old"
old, new = base/"output",ROOT/"new/output"
historic = Path("output/mhd_benchmarks/planar")
planar = new/"mhd_benchmarks/planar"
eps = np.finfo(float).eps


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (ROOT/name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def equal(path,baseline):
    assert path.read_bytes() == baseline.read_bytes(), (path, baseline)


def pair(path, baseline):
    with np.load(path) as a, np.load(baseline) as b:
        assert set(a.files) == set(b.files), path
        digest = sha256()
        for key in sorted(a.files):
            x,y = a[key],b[key]
            assert x.shape==y.shape and x.dtype==y.dtype and x.tobytes()==y.tobytes(), (path,key)
            if x.dtype.kind in "fc":
                assert np.isfinite(x).all(), (path,key)
            digest.update(key.encode()+str(x.dtype).encode()+str(x.shape).encode()+x.tobytes())
        row = dict(path=str(path.relative_to(ROOT)),baseline=str(baseline),arrays=len(a.files),
                   sha256=digest.hexdigest())
        if "face_flux" in a:
            if "face_kind" in a:
                div = cylindrical_flux(a)
            else:
                _,div = planar_flux(a)
                h = a["history"]
                assert h[0,0]==0 and np.all(np.diff(h[:,0])>0.) and h[-1,0]==a["time"]
                assert h[:,2].max()<64*eps and h[:,3].max()<1.e-11 and h[:,4].min()>0.
                row.update(steps=len(h)-1,peak_relative=h[:,2].max(),peak_absolute=h[:,1].max(),
                           conservation=h[:,3].max(),min_pressure=h[:,4].min())
            assert div < 64*eps
            row.update(independent_relative=div)
        return row


def archived():
    archive = Path("output/fast_rz/baseline.tgz")
    with tarfile.open(archive) as tar:
        for path in sorted((base/"movingmesh").glob("*.py")):
            assert tar.extractfile(str(path.relative_to(base))).read()==path.read_bytes()
    for module in ("ct","mhd","hlld","mesh","hydro","radial","riemann","transport"):
        equal(Path(f"movingmesh/{module}.py"),base/f"movingmesh/{module}.py")
    equal(ROOT/"old/hydro_steps.csv",ROOT/"new/hydro_steps.csv")
    equal(ROOT/"logs/hydro_old.txt",ROOT/"logs/hydro_new.txt")
    print("Hydro steps",len(read(ROOT/"new/hydro_steps.csv")))
    for suite,count in (("cylindrical",27),("rj",4)):
        pairs = [pair(p,old/suite/p.name) for p in sorted((new/suite).glob("*.npz"))]
        assert len(pairs)==count
        for p in (new/suite).glob("*.csv"):
            equal(p,old/suite/p.name)
        write(suite+"_pairs.csv",pairs)
        print(suite,len(pairs),"snapshots",sum(r["arrays"] for r in pairs),"identical arrays")
    equal(planar/"stretched_shocks.csv",Path("output/mhd_validation/stretched_shocks.csv"))
    shocks = read(planar/"stretched_shocks.csv")
    assert len(shocks)==len({(r["nx"],r["ny"],r["jitter"],r["seed"]) for r in shocks})==320
    print("Stretched shocks",len(shocks),max(float(r["peak_rel_divB"]) for r in shocks))


def periodic():
    data = {}
    for table in ("benchmarks.csv","fine.csv","blasts/blasts.csv"):
        equal(planar/table,historic/table)
        for row in read(planar/table):
            key = (row["case"],int(row["n"]))
            if key in data:
                assert key==("blast",48)
                pair(planar/"blast_48.npz",planar/"blasts/blast_48.npz")
            data[key] = row
    assert len(data)==28
    pairs = []
    for (case,n), row in sorted(data.items()):
        path = Path("blasts" if case=="blast" else "")/f"{case}_{n}.npz"
        p = pair(planar/path,historic/path)
        assert p["steps"]==int(row["steps"]) and p["peak_relative"]==float(row["peak_rel_divB"])
        pairs.append(p)
    for name in ("reference.npz","reference_8192.npz","reference_16384.npz"):
        pair(planar/name,historic/name)
    write("planar_pairs.csv",pairs)
    print("Planar MHD",len(pairs),"cases",sum(r["steps"] for r in pairs),"steps",
          sum(r["arrays"] for r in pairs),"identical arrays")
    for k in ("peak_relative","peak_absolute","independent_relative","conservation","min_pressure"):
        print(k,(min if k=="min_pressure" else max)(r[k] for r in pairs))
    for k in ("fallbacks","retries"):
        print(k,sum(int(r[k]) for r in data.values()))


def sphere():
    """Count actual time groups. A requested hierarchy may fall back locally."""
    cases = []
    for case in END:
        for n in (16,32,64,128):
            if case in CT:
                modes = ["ref","mesh","jax"] if n<128 else []
            elif case=="uniform" and n==128:
                modes = []
            else:
                modes = ["global","five"]
                if case in ("blast","adaptive") or n<=32:
                    modes += ["ref","mesh","jax"]
                if n<128 and case!="uniform":
                    modes.append("two")
            baseline = "jax" if case in CT else "global"
            for mode in modes:
                path = ROOT/f"rz/{case}_{n}_{mode}"
                row, = read(path.with_suffix(".csv"))
                assert (row["case"],int(row["n"]),row["mode"])==(case,n,mode)
                with np.load(path.with_suffix(".npz")) as d, np.load(ROOT/f"rz/{case}_{n}_{baseline}.npz") as b:
                    np.testing.assert_array_equal(d["initial_sites"],b["initial_sites"])
                    if mode!="ref":
                        np.testing.assert_array_equal(d["initial_U"],b["initial_U"])
                    row["start_L1"] = abs(d["initial_U"]-b["initial_U"]).sum()/abs(b["initial_U"]).sum()
                    assert row["start_L1"] < 1.e-11
                    assert d["clocks"].sum()==int(row["syncs"])
                    assert d["clocks"]@np.arange(6)==int(row["steps"])
                    assert (d["clocks"][2:].sum()>0)==(mode in ("two","five"))
                    assert np.isfinite(d["q"]).all() and d["q"][:,[0,4]].min()>0.
                    assert float(row["t"])==END[case] and float(row["min_p"])>0.
                    start = d["initial_U"][:,[0,2,4]].sum(axis=0)
                    delta = d["U"][:,[0,2,4]].sum(axis=0)+d["transfer"]-start
                    assert (abs(delta)/np.maximum(abs(start),1.)).max()<=float(row["budget"])+1.e-14
                    assert float(row["budget"])<1.e-10
                    if case in CT:
                        assert cylindrical_flux(d) == float(row["independent"]) and float(row["divB"])<64*eps
                    if case=="adaptive":
                        assert int(row["splits"])+int(row["merges"]) > 0
                    for k in range(1,6):
                        row[f"groups_{k}"] = d["clocks"][k]
                    cases.append(row)
    assert len(cases)==110
    write("rz_cases.csv",cases)
    print("Direct R-z cases",len(cases),"max initial relative L1",max(r["start_L1"] for r in cases))
    print("Largest relative budget, CT residual",max(float(r["budget"]) for r in cases),
          max(float(r["divB"]) for r in cases))
    for n,case in product((32,64,128),("blast","adaptive")):
        with np.load(ROOT/f"rz/{case}_{n}_global.npz") as a, np.load(ROOT/f"far/{case}_{n}_farglobal.npz") as b:
            for key in ("initial_U","initial_sites","points","clocks","U","volume"):
                np.testing.assert_array_equal(a[key],b[key])
    for n,mode in product((16,32,64),("replayed","half")):
        with np.load(ROOT/f"rz/blast_{n}_five.npz") as a, np.load(ROOT/f"replay/blast_{n}_{mode}.npz") as b:
            np.testing.assert_array_equal(a["points"],b["points"])
            np.testing.assert_allclose(a["volume"],b["volume"],rtol=2.e-11,atol=0.)
    orders = read(ROOT/"temporal_order.csv")
    assert len(orders)==8
    for row in orders:
        if row["p_total"]:
            assert all(1.75<float(row[k])<2.25 for k in ("p_total","p_inner","p_outer"))
    assert len(read(ROOT/"far/summary.csv"))==12
    assert len(read(ROOT/"timing/times.csv"))==32
    assert len(read(ROOT/"profiles/summary.csv"))==55
    assert len(read(ROOT/"overlap.csv"))==42
    print("Matched geometry and rescaled controls verified")


if __name__=="__main__":
    archived()
    sphere()
    periodic()
