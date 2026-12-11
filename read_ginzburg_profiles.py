"""Sample the vector curves from the v1 arXiv source archive, without raster fitting.

Run with NumPy and PyMuPDF, passing 2611.31387v1.tar.gz as the only argument.
"""

import sys
import tarfile
from pathlib import Path

import numpy as np
import pymupdf

OUT = Path("output/rotating_flow/comparison")


def drawings(archive, filename):
    with tarfile.open(archive) as tar:
        data = tar.extractfile(filename).read()
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        return doc[0].get_drawings()


def read(archive):
    OUT.mkdir(parents=True, exist_ok=True)
    fig = drawings(archive, "numerical_solutions_vs_simulations_condensed_new.pdf")
    # Fig. 1. Use only the dashed simulation paths. Coordinates are in PDF
    # points from the upper left. The x ticks at 1 and 10 kpc set one decade.
    r = np.array([2., 3., 4., 5., 6., 7.5, 9., 11.25, 15., 20., 22.5, 30., 45., 60., 75., 100.])
    decade = fig[192]["rect"].x0 - fig[190]["rect"].x0
    # The thin gray velocity line is the nonrotating comparison in Fig. 1.
    xy = np.array(fig[274]["items"][0][1:])
    log_x = (xy[:, 0]-fig[355]["rect"].x0)/decade
    y0, y1 = fig[316]["rect"].y0, fig[336]["rect"].y0
    v_sph = 10.*2**((np.interp(np.log10(r), log_x, xy[:, 1])-y0)/(y1-y0))
    np.testing.assert_allclose(v_sph*np.sqrt(r), 51.81, rtol=.001)
    for name, paths in [("unmasked", [108, 176, 270, 359]), ("masked", [101, 169, 263, 352])]:
        columns = [r]
        # Calibration pairs are major/minor tick indices and their plotted values.
        axes = [(104, 44, 1.e-4, 47, 1.e-3), (172, 162, 1., 168, 7.),
                (266, 230, 10., 232, 100.), (355, 316, 10., 336, 20.)]
        for path, (spine, a, lo, b, hi) in zip(paths, axes):
            line = fig[path]
            assert "11.1" in line["dashes"] and all(k[0] == "l" for k in line["items"])
            x, y = np.array([line["items"][0][1], *[k[2] for k in line["items"]]]).T
            log_r = (x-fig[spine]["rect"].x0)/decade
            assert np.all(np.diff(log_r) > 0) and log_r[0] < np.log10(r[0]) < np.log10(r[-1]) < log_r[-1]
            y0, y1 = fig[a]["rect"].y0, fig[b]["rect"].y0
            f = (np.interp(np.log10(r), log_r, y)-y0)/(y1-y0)
            values = lo+(hi-lo)*f if spine == 172 else lo*(hi/lo)**f
            columns.append(values)
        np.savetxt(OUT/f"fig1_{name}.csv", np.column_stack([*columns, v_sph]), delimiter=",",
                   header="r_kpc,nH_cm3,T_MK,K_keV_cm2,inward_kms,spherical_kms", comments="", fmt="%.5g")

    # Fig. 3. Calibrate both axes with adjacent powers of ten.
    fig = drawings(archive, "vr_vs_dx.pdf")
    x, y = np.array([(.5*(g["rect"].x0+g["rect"].x1), .5*(g["rect"].y0+g["rect"].y1))
                     for g in fig[4:7][::-1]]).T
    dx = 10**((x-fig[7]["rect"].x0)/(fig[9]["rect"].x0-fig[7]["rect"].x0))
    speed = 10**(1+(y-fig[64]["rect"].y0)/(fig[67]["rect"].y0-fig[64]["rect"].y0))
    np.testing.assert_allclose(dx, [60, 120, 240], rtol=.04)
    np.savetxt(OUT/"fig3.csv", np.column_stack((dx, speed)), delimiter=",",
               header="dx_pc,inward_kms", comments="", fmt="%.4g")
    print("Fig. 3 power-law slope", np.polyfit(np.log(dx), np.log(speed), 1)[0])


if __name__ == "__main__":
    read(sys.argv[1])

