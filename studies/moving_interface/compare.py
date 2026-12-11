"""Collect the matched clocks, integrate the shell reference and compare final fields."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from movingmesh.benchmarks.validate_fast_rz import ROOT as ARCHIVE, END, RADIUS

from studies.standard_compare import shells
from studies.standard_compare.overlap import differences

HERE = Path("output/moving_interface")


def write(path, rows):
    with path.open("w",newline="") as stream:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read(file):
    with file.open() as stream:
        return next(csv.DictReader(stream))


def projected(path, label):
    shells.OUT = HERE/"profiles"/label
    shells.OUT.mkdir(parents=True,exist_ok=True)
    save = path.stem.split("_")[1] in ("64","128")
    return shells.compare(path,save)


def data():
    for label, root in (("current", HERE/"rz"),("classic",HERE/"classic"),
                        ("fixed",HERE/"fixed/classic"),("fixed_tapered",HERE/"fixed/tapered"),
                        ("archive",ARCHIVE/"rz")):
        for path in sorted(root.glob("*.npz")):
            name,n,mode = path.stem.split("_")
            if name not in ("blast","adaptive","pulse","sod","uniform","contact") or mode not in ("global","five","two"):
                continue
            if label=="archive" and mode!="five":
                continue
            yield label, path, name, int(n), mode


def collect():
    rows = []
    for label,path,name,n,mode in data():
        row = read(path.with_suffix(".csv"))
        row.update(version=label)
        base = HERE/"rz"/f"{name}_{n}_global.npz"
        if not base.exists() and label=="archive":
            continue
        with np.load(path) as a, np.load(base) as b:
            for k in ("initial_sites","initial_U"):
                np.testing.assert_array_equal(a[k],b[k])
            assert np.isfinite(a["U"]).all() and np.all(a["q"][:,[0,4]]>0.)
            assert float(row["t"])==END[name] and float(row["min_p"])>0.
            first = a["initial_U"][:,[0,2,4]].sum(axis=0)
            balance = a["U"][:,[0,2,4]].sum(axis=0)+a["transfer"]-first
            row["budget_final"] = np.max(abs(balance)/np.maximum(abs(first),1.))
            assert row["budget_final"] < 1.e-10 and float(row["budget"]) < 1.e-10
            if label=="fixed" or (label=="classic" and mode=="global"):
                with np.load(ARCHIVE/"rz"/path.name) as old:
                    row["reproduced_archive"] = all(np.array_equal(a[k],old[k])
                                                    for k in ("U","points","clocks"))
                    if label == "fixed" and name == "blast" and n <= 64:
                        assert row["reproduced_archive"]
            if name in ("blast","adaptive"):
                near = cKDTree(a["points"]).query(a["points"],k=2)[0][:,1]*(n/RADIUS)
                row.update(min_sep=near.min(),close_sites=np.count_nonzero(near<.15))
        row["error_primary"] = float(row["error"])
        if name in ("blast","adaptive"):
            row.update(projected(path,label))
            row["error_primary"] = row["L1_8192"]
        if label == "archive":
            cmp = ARCHIVE/"rz"
        elif label in ("fixed","classic"):
            cmp = HERE/"classic"
        else:
            cmp = HERE/"rz"
        full = read(cmp/f"{name}_{n}_global.csv")
        row["work_fraction"] = int(row["updates"])/int(full["updates"])
        row["steps_fraction"] = int(row["steps"])/int(full["steps"])
        rows.append(row)
    write(HERE/"results.csv",rows)
    extras=[]
    for label in ("forced","replay"):
        for path in sorted((HERE/label).glob("blast_*.npz")):
            if path.stem.endswith("_five"):
                continue
            row=projected(path,label)
            extras.append(dict(version=label,**row))
    write(HERE/"controls.csv",extras)


def intersections():
    rows=[]
    for n in (64,128,256):
        for name in ("blast","adaptive"):
            new = HERE/"rz"/f"{name}_{n}_global.npz"
            old = HERE/"classic"/new.name
            for label,left,right in (("current",new,HERE/"rz"/f"{name}_{n}_five.npz"),
                                     ("classic",old,HERE/"classic"/f"{name}_{n}_five.npz"),
                                     ("pinned",ARCHIVE/"rz"/old.name,ARCHIVE/"rz"/f"{name}_{n}_five.npz"),
                                     ("fixed",old,HERE/"fixed/classic"/f"{name}_{n}_five.npz"),
                                     ("fixed_tapered",new,HERE/"fixed/tapered"/f"{name}_{n}_five.npz")):
                if n == 256 and label != "current":
                    continue
                row = dict(case=name,n=n,version=label,**differences(left,right))
                rows.append(row)
                print(name,n,label,row["density"],row["pressure"],row["velocity"],flush=True)
    write(HERE/"overlap.csv",rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overlap",action="store_true")
    if parser.parse_args().overlap:
        intersections()
    else:
        collect()
