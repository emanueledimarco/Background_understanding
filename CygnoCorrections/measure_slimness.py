import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import pickle
import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(1)

from data_reading.read_data_2D import _get_cached_cluster_image

with open("data/cache/cygno_clusters_dataset.pkl", "rb") as f:
    bundle = pickle.load(f)
sim_dict, data_dict = bundle["sim"], bundle["data"]


def inspect_shape_and_angle(clusters, thr=1.5):
    imgs = torch.stack([_get_cached_cluster_image(c, 64) for c in clusters[:1000]])
    imgs = F.relu(imgs).numpy()
    mask = (imgs > thr).astype(np.float32)
    core = imgs * mask
    norm = core.sum(axis=(-1, -2), keepdims=True) + 1e-8
    w = core / norm

    g = np.arange(64, dtype=np.float32)
    yy, xx = np.meshgrid(g, g, indexing="ij")
    xm = (w * xx).sum(axis=(-1, -2), keepdims=True)
    ym = (w * yy).sum(axis=(-1, -2), keepdims=True)
    dx, dy = xx - xm, yy - ym
    cxx = (w * dx * dx).sum(axis=(-1, -2))
    cyy = (w * dy * dy).sum(axis=(-1, -2))
    cxy = (w * dx * dy).sum(axis=(-1, -2))

    tr = cxx + cyy
    det = np.sqrt(np.maximum((cxx - cyy) ** 2 + 4.0 * cxy ** 2, 1e-8))
    lmax = 0.5 * (tr + det)
    lmin = np.maximum(0.5 * (tr - det), 1e-6)
    length = 2.0 * np.sqrt(lmax)
    width = 2.0 * np.sqrt(lmin)
    ecc = np.sqrt(np.maximum(1.0 - lmin / lmax, 0.0))

    # Angolo asse maggiore in gradi [-90, 90]: 0 = orizzontale (X), +-90 = verticale (Y)
    angle = np.degrees(0.5 * np.arctan2(2.0 * cxy, cxx - cyy))
    frac_x = float(np.mean(np.abs(angle) < 30.0))   # atteso 0.333 se isotropo
    frac_y = float(np.mean(np.abs(angle) > 60.0))   # atteso 0.333 se isotropo
    return width, length, ecc, frac_x, frac_y, (float(cxx.mean()), float(cyy.mean()))


for z in [5.0, 25.0, 46.5]:
    sk = (z, 0.0214, 1450.0)
    dks = sorted([k for k in data_dict if abs(k[0] - z) < 1e-4], key=lambda k: k[3])
    dk = dks[len(dks) // 2]
    print(f"\n=== z = {z} cm ===")
    for name, cl in [("SIM ", sim_dict[sk]), ("DATA", data_dict[dk])]:
        w, l, e, fx, fy, (mxx, myy) = inspect_shape_and_angle(cl)
        print(
            f"  {name} | W q[25,50,75]={np.percentile(w, [25, 50, 75]).round(2)} "
            f"| L q[25,50,75]={np.percentile(l, [25, 50, 75]).round(2)} "
            f"| L-W q50={np.median(l - w):.2f} | Ecc q50={np.median(e):.3f} "
            f"| fracX={fx:.3f} fracY={fy:.3f} | <cxx>={mxx:.2f} <cyy>={myy:.2f}"
        )