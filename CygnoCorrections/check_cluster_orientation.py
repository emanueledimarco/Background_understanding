"""
Test sull'orientazione dei cluster, DATA vs SIM (slide 32, punto 1 della review).

Domanda: nei DATI c'e' un'orientazione preferita dell'asse principale dei
cluster (assi fissi del laboratorio, es. lungo x o y del sensore)?
  - se si'  -> ha senso una PSF anisotropa con theta fisso/appreso globalmente;
  - se no   -> theta va allineato all'asse proprio di ogni cluster SIM.

Il pkl (~20 GB) viene letto con un Unpickler che sostituisce la classe Cluster
con una versione leggera: i momenti vengono calcolati dai pixel in __setstate__
e i pixel scartati subito, quindi la RAM resta piccola.

Per ogni cluster:  angolo = 0.5*atan2(2 cxy, cxx - cyy)  in [-90, 90) gradi,
eccentricita' = sqrt(1 - lmin/lmax), length/width = 2 sqrt(lambda), dai pixel
(x, y, q) con peso q > soglia.

Statistica di orientazione (dati assiali):
  C = <cos 2θ>, S = <sin 2θ>, R = sqrt(C²+S²), direzione media = 0.5 atan2(S, C)
  Rayleigh: Z = N R², p ≈ exp(-Z). Isotropo -> R ~ 1/sqrt(N).

Uso:
  OMP_NUM_THREADS=1 python check_cluster_orientation.py \
      [--pkl data/cache/cygno_clusters_dataset.pkl] [--outdir plot/orientation] \
      [--ecc-min 0.6] [--q-thr 0.0]
"""

import argparse
import os
import pickle
import time

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

Q_THR = 0.0  # soglia sui pixel per i momenti (impostata da --q-thr)


class _LightCluster:
    """Rimpiazza data_reading.cluster.Cluster durante l'unpickling."""

    __slots__ = ("v",)

    def __setstate__(self, state):
        if isinstance(state, tuple):  # (dict, slots) per sicurezza
            state = state[0]
        pix = np.asarray(state["pix"], dtype=np.float64)
        self.v = _moments(pix) + tuple(
            float(state.get(k, np.nan)) for k in ("integral", "xmean", "ymean")
        )


def _moments(pix):
    if pix.ndim != 2 or pix.shape[0] < 3:
        return (np.nan,) * 5
    q = pix[:, 2]
    m = q > Q_THR
    if m.sum() < 3:
        return (np.nan,) * 5
    x, y, w = pix[m, 0], pix[m, 1], q[m]
    w = w / w.sum()
    xm, ym = (w * x).sum(), (w * y).sum()
    dx, dy = x - xm, y - ym
    cxx, cyy, cxy = (w * dx * dx).sum(), (w * dy * dy).sum(), (w * dx * dy).sum()
    disc = np.sqrt((cxx - cyy) ** 2 + 4 * cxy * cxy)
    lmax = max(0.5 * (cxx + cyy + disc), 1e-9)
    lmin = max(0.5 * (cxx + cyy - disc), 1e-9)
    theta = 0.5 * np.arctan2(2 * cxy, cxx - cyy)
    ecc = np.sqrt(max(0.0, 1 - lmin / lmax))
    return (theta, ecc, 2 * np.sqrt(lmax), 2 * np.sqrt(lmin), float(m.sum()))


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if name == "Cluster" and module.endswith("cluster"):
            return _LightCluster
        if module.startswith("torch"):
            # eventuali tensori in cache sugli oggetti: non servono
            return lambda *a, **k: None
        return super().find_class(module, name)


COLS = ["theta", "ecc", "length", "width", "npix", "integral", "xmean", "ymean"]


def _flatten(dct, is_data, runs=None):
    rows, keys, key_id, run_col = [], [], [], []
    for ik, (key, clusters) in enumerate(dct.items()):
        keys.append(tuple(float(x) for x in key))
        rr = None if runs is None else runs.get(key)
        for ic, c in enumerate(clusters):
            if not isinstance(c, _LightCluster):
                continue
            rows.append(c.v)
            key_id.append(ik)
            run_col.append(-1 if rr is None or ic >= len(rr) else int(rr[ic]))
    arr = np.asarray(rows, dtype=np.float64).reshape(-1, len(COLS))
    out = {c: arr[:, i] for i, c in enumerate(COLS)}
    out["key_id"] = np.asarray(key_id, dtype=np.int32)
    out["z"] = np.asarray([keys[i][0] for i in key_id], dtype=np.float64)
    out["run"] = np.asarray(run_col, dtype=np.int64)
    out["is_data"] = np.full(len(key_id), is_data)
    return out, keys


def axial_stats(theta):
    theta = theta[np.isfinite(theta)]
    n = len(theta)
    if n == 0:
        return dict(n=0, R=np.nan, dir_deg=np.nan, Z=np.nan, p=np.nan)
    C, S = np.cos(2 * theta).mean(), np.sin(2 * theta).mean()
    R = float(np.hypot(C, S))
    Z = n * R * R
    return dict(
        n=n,
        R=R,
        dir_deg=float(np.degrees(0.5 * np.arctan2(S, C))),
        Z=float(Z),
        p=float(np.exp(-Z)) if Z < 700 else 0.0,
    )


def main():
    global Q_THR
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", default="data/cache/cygno_clusters_dataset.pkl")
    ap.add_argument("--outdir", default="plot/orientation")
    ap.add_argument("--ecc-min", type=float, default=0.6,
                    help="angolo definito solo per cluster allungati")
    ap.add_argument("--q-thr", type=float, default=0.0,
                    help="soglia sui pixel (ADU) per i momenti")
    args = ap.parse_args()
    Q_THR = args.q_thr
    os.makedirs(args.outdir, exist_ok=True)

    t0 = time.time()
    print(f"Lettura {args.pkl} (unpickler leggero)...", flush=True)
    with open(args.pkl, "rb") as f:
        bundle = _Unpickler(f).load()
    print(f"  fatto in {time.time() - t0:.0f} s", flush=True)

    d, dkeys = _flatten(bundle["data"], True, bundle.get("data_runs"))
    s, skeys = _flatten(bundle["sim"], False)
    del bundle

    npz = os.path.join(args.outdir, "cluster_orientation.npz")
    np.savez_compressed(
        npz,
        **{f"data_{k}": v for k, v in d.items()},
        **{f"sim_{k}": v for k, v in s.items()},
        data_keys=np.asarray(dkeys, dtype=object),
        sim_keys=np.asarray(skeys, dtype=object),
    )
    print(f"Salvati i momenti per cluster in {npz}")

    # ------------------------------------------------------------------
    # Statistiche
    # ------------------------------------------------------------------
    def sel(x):
        return np.isfinite(x["theta"]) & (x["ecc"] > args.ecc_min)

    lines = []

    def log(msg=""):
        print(msg)
        lines.append(msg)

    log(f"Cluster: DATA {len(d['theta'])}, SIM {len(s['theta'])}; "
        f"allungati (ecc > {args.ecc_min}): DATA {sel(d).sum()}, SIM {sel(s).sum()}")
    log("")
    log("Orientazione (assiale) dei cluster allungati")
    log(f"{'campione':<22}{'N':>9}{'R':>9}{'R*sqrt(N)':>11}{'dir [deg]':>11}{'p Rayleigh':>13}")

    zs = sorted(set(np.unique(d["z"])) | set(np.unique(s["z"])))
    for name, x in (("DATA", d), ("SIM", s)):
        for zz in [None] + zs:
            m = sel(x) & (True if zz is None else (x["z"] == zz))
            st = axial_stats(x["theta"][m])
            lab = f"{name} {'tutti' if zz is None else f'z={zz:g}'}"
            log(f"{lab:<22}{st['n']:>9}{st['R']:>9.4f}{st['R'] * np.sqrt(max(st['n'], 1)):>11.1f}"
                f"{st['dir_deg']:>11.1f}{st['p']:>13.2e}")

    # per chiave DATA e per run: la direzione e' stabile?
    log("")
    log("Per chiave DATA (z, P, T, H): N, R, direzione")
    per_key = []
    for ik, key in enumerate(dkeys):
        m = sel(d) & (d["key_id"] == ik)
        st = axial_stats(d["theta"][m])
        per_key.append((key, st))
        log(f"  {str(key):<30} N={st['n']:>7}  R={st['R']:.3f}  dir={st['dir_deg']:6.1f}")

    runs = np.unique(d["run"][d["run"] >= 0])
    per_run = []
    for r in runs:
        m = sel(d) & (d["run"] == r)
        st = axial_stats(d["theta"][m])
        if st["n"] >= 30:
            per_run.append((r, st))

    with open(os.path.join(args.outdir, "orientation_summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")

    # ------------------------------------------------------------------
    # Plot
    # ------------------------------------------------------------------
    bins = np.linspace(-90, 90, 37)
    ncol = len(zs) + 1
    fig, axes = plt.subplots(2, ncol, figsize=(3.6 * ncol, 6.6), squeeze=False)
    for j, zz in enumerate([None] + zs):
        ax = axes[0, j]
        for name, x, col in (("DATA", d, "k"), ("SIM", s, "tab:red")):
            m = sel(x) & (True if zz is None else (x["z"] == zz))
            if m.sum() == 0:
                continue
            ax.hist(np.degrees(x["theta"][m]), bins=bins, density=True,
                    histtype="step", lw=1.8, color=col, label=f"{name} ({m.sum()})")
        ax.axhline(1 / 180, color="gray", ls=":", lw=1)
        ax.set_title("tutti gli z" if zz is None else f"z = {zz:g} cm", fontsize=10)
        ax.set_xlabel("angolo asse principale [deg]")
        ax.legend(fontsize=7)

        ax = axes[1, j]
        for name, x, col in (("DATA", d, "k"), ("SIM", s, "tab:red")):
            m = np.isfinite(x["ecc"]) & (True if zz is None else (x["z"] == zz))
            if m.sum() == 0:
                continue
            ax.hist(x["ecc"][m], bins=np.linspace(0, 1, 41), density=True,
                    histtype="step", lw=1.8, color=col, label=name)
        ax.axvline(args.ecc_min, color="gray", ls="--", lw=1)
        ax.set_xlabel("eccentricità")
        ax.legend(fontsize=7)
    axes[0, 0].set_ylabel("densità")
    axes[1, 0].set_ylabel("densità")
    fig.suptitle(f"Orientazione dei cluster (ecc > {args.ecc_min}); linea punteggiata = isotropo")
    fig.tight_layout()
    p1 = os.path.join(args.outdir, "orientation_vs_z.png")
    fig.savefig(p1, dpi=140)
    plt.close(fig)

    # stabilita' della direzione per chiave e per run
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    ax = axes[0]
    kz = np.array([k[0] for k, _ in per_key])
    kR = np.array([st["R"] for _, st in per_key])
    kd = np.array([st["dir_deg"] for _, st in per_key])
    kn = np.array([st["n"] for _, st in per_key])
    ok = kn >= 30
    sc = ax.scatter(kd[ok], kR[ok], c=kz[ok], s=12 + 30 * np.log10(kn[ok]), cmap="viridis")
    ax.scatter(kd[ok], 1 / np.sqrt(kn[ok]), marker="_", c="gray", s=40,
               label="R atteso se isotropo")
    plt.colorbar(sc, ax=ax, label="z [cm]")
    ax.set_xlabel("direzione media [deg]")
    ax.set_ylabel("R")
    ax.set_xlim(-90, 90)
    ax.set_title("Chiavi DATA (N ≥ 30)")
    ax.legend(fontsize=8)

    ax = axes[1]
    if per_run:
        rr = np.array([r for r, _ in per_run])
        ax.errorbar(rr, [st["dir_deg"] for _, st in per_run], fmt="o", ms=3,
                    color="k", label="direzione media")
        ax2 = ax.twinx()
        ax2.plot(rr, [st["R"] for _, st in per_run], "s", ms=3, color="tab:blue")
        ax2.set_ylabel("R", color="tab:blue")
        ax.set_ylim(-90, 90)
        ax.set_xlabel("run")
        ax.set_ylabel("direzione media [deg]")
        ax.set_title("DATA per run (N ≥ 30)")
    else:
        ax.text(0.5, 0.5, "data_runs assente nel pkl", ha="center", transform=ax.transAxes)
    fig.tight_layout()
    p2 = os.path.join(args.outdir, "orientation_per_key_run.png")
    fig.savefig(p2, dpi=140)
    plt.close(fig)
    print(f"Plot: {p1}\n      {p2}")


if __name__ == "__main__":
    main()
