#!/usr/bin/env python
"""Gallerie dei toy corretti per diverse condizioni dei dati (P, T, H) e diverse z.

Per ogni z si generano gli stessi toy SIM (stesso seme) e li si corregge con
ciascuna chiave dei dati: le differenze tra gallerie alla stessa z vengono solo
dalla condizione. Le tracce lunghe sono a z fissa (parallele al piano delle GEM):
tutta la traccia ha la stessa diffusione SIG0_2 + D2*z.

uso (da CygnoCorrections, dopo source ~/cernbox/scripts/cygno_env_py315.sh):
    python results/toy_tests/gallery_conditions.py [--model results/v47_run1/best_model.pt]
        [--z 5 25 46.5] [--cond media Pmin Pmax ...] [--nrep 24] [--no-gallery]

Uscite in plot/report/conditions/:
    gallery_<cond>_z<z>.png   una galleria per (condizione, z), chiave nel titolo
    summary.png               luce CORR/SIM e Δσ² per caso, condizione e z
    metrics.json              le stesse metriche in forma numerica
"""
import torch  # PRIMA di scipy/toys: l'ordine inverso puo' dare segfault (OpenMP)
import argparse, json, os, sys
import numpy as np
import torch.nn.functional as F
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", ".."))); sys.path.insert(0, HERE)
import toys  # noqa: E402
from training.apply_correction import load_transport_model  # noqa: E402
from plot_toys import draw_gallery, ROOT_RC  # noqa: E402

SIZE, R_POS, CENTER = 256, 300.0, 1152.0
SIM_KEY = (0.0214, 1450.0)
# condizioni del training (v4.7, normalizzazione del cond_encoder): P 0.910±0.009 bar, T 21.28±0.15 °C, H 1.35±0.21
CONDS = {
    "media":    (0.910, 21.3, 1.35),
    "Pmin":     (0.892, 21.3, 1.35),
    "Pmax":     (0.928, 21.3, 1.35),
    "Tmin":     (0.910, 21.0, 1.35),
    "Tmax":     (0.910, 21.6, 1.35),
    "Hmin":     (0.910, 21.3, 0.93),
    "Hmax":     (0.910, 21.3, 1.77),
    "extremeA": (0.892, 21.6, 1.77),
    "extremeB": (0.928, 21.0, 0.93),
}
LABEL = {"media": "avg", "Pmin": "P −2σ", "Pmax": "P +2σ", "Tmin": "T −2σ", "Tmax": "T +2σ",
         "Hmin": "H −2σ", "Hmax": "H +2σ", "extremeA": "P−, T+, H+ (2σ)", "extremeB": "P+, T−, H− (2σ)"}
CASES = [
    ("Fe55",           dict(kind="spot")),
    ("MIP L=100",      dict(kind="track", length=100, dedx="flat", per_px=60.0, angle=0.4)),
    ("Bragg L=120",    dict(kind="track", length=120, dedx="bragg", per_px=300.0, angle=-0.7)),
    ("Bragg L=120 x5", dict(kind="track", length=120, dedx="bragg", per_px=1500.0, angle=-0.7)),
    ("denso L=6 (NR)", dict(kind="track", length=6, dedx="bragg", per_px=5000.0, angle=1.0)),
    ("curva L=80",     dict(kind="track", length=80, dedx="flat", per_px=150.0, angle=0.0, curvature=2.0)),
]


def fe_light(z):  # luce dello spot 55Fe nella SIM a z (come in run_toys.py)
    return float(np.interp(z, [5.0, 25.0, 46.5], [7300.0, 11000.0, 11500.0]))


def gen(case, z, rng):
    c = dict(case); kind = c.pop("kind")
    if kind == "spot":
        return toys.make_cluster("spot", z, fe_light(z), size=SIZE, rng=rng)[0]
    per_px = c.pop("per_px")
    return toys.make_cluster("track", z, per_px * c["length"], size=SIZE, rng=rng, **c)[0]


@torch.no_grad()
def correct(model, imgs, z, cond, seed):
    B = imgs.shape[0]; torch.manual_seed(seed)
    x = torch.as_tensor(imgs, dtype=torch.float32).unsqueeze(1)
    sc = torch.tensor([[z, *SIM_KEY]] * B, dtype=torch.float32)
    dc = torch.tensor([[z, *cond]] * B, dtype=torch.float32)
    pos = torch.tensor([[CENTER + R_POS, CENTER]] * B)
    return F.relu(model(x, sc, dc, None, sim_pos=pos)["pred_images"])[:, 0].numpy()


def metrics(sims, cors, thr=1.5):
    out = dict(I=[], dw2=[], dext=[])
    for s, c in zip(sims, cors):
        s = np.clip(s, 0, None)
        if (s > thr).sum() < 3 or (c > thr).sum() < 3:
            continue
        H, W = s.shape; yy, xx = np.mgrid[0:H, 0:W]
        def mom(img, axis=None):
            w = np.where(img > thr, img, 0.0); I = w.sum(); xm, ym = (w * xx).sum() / I, (w * yy).sum() / I
            if axis is None:
                cv = np.cov(np.stack([xx.ravel(), yy.ravel()]), aweights=w.ravel() + 1e-12); axis = np.linalg.eigh(cv)[1][:, 1]
            u = (xx - xm) * axis[0] + (yy - ym) * axis[1]; v = -(xx - xm) * axis[1] + (yy - ym) * axis[0]
            o = np.argsort(u.ravel()); cw = np.cumsum(w.ravel()[o]) / I
            q = np.interp([0.02, 0.98], cw, u.ravel()[o])
            return img.sum(), (w * v * v).sum() / I, q[1] - q[0], axis
        Is, vs, es, ax_ = mom(s); Ic, vc, ec, _ = mom(c, ax_)
        out["I"].append(Ic / Is); out["dw2"].append(vc - vs); out["dext"].append(ec - es)
    return {k: (float(np.mean(v)), float(np.std(v) / np.sqrt(len(v)))) for k, v in out.items()}


def summary_plot(res, zs, conds, ver, fname):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update(ROOT_RC)
    names = [n for n, _ in CASES]
    fig, ax = plt.subplots(2, len(names), figsize=(4.2 * len(names), 8.6), squeeze=False)
    cols = {z: c for z, c in zip(zs, ["#0000CC", "#008800", "#CC0000", "#CC00CC", "#000000"])}
    xs = np.arange(len(conds))
    for j, n in enumerate(names):
        for k, z in enumerate(zs):
            off = (k - (len(zs) - 1) / 2) * 0.18
            for row, key in enumerate(("I", "dw2")):
                v = np.array([res[f"{c}|{z}|{n}"][key] for c in conds])
                ax[row, j].errorbar(xs + off, v[:, 0], yerr=v[:, 1], fmt="o", ms=4.5, color=cols[z],
                                    elinewidth=1, capsize=0, label=f"z = {z:g} cm")
        ax[0, j].axhline(1.0, color="k", ls="--", lw=0.8); ax[1, j].axhline(0.0, color="k", ls="--", lw=0.8)
        ax[0, j].set_title(n, fontsize=11)
        for row, yl in enumerate(("luce CORR / SIM", "Δσ²_trasv [px²]")):
            ax[row, j].set_xticks(xs); ax[row, j].set_xticklabels([LABEL[c] for c in conds], rotation=60, ha="right", fontsize=8)
            ax[row, j].tick_params(axis="x", which="minor", bottom=False, top=False)
            ax[row, j].set_ylabel(yl, loc="top")
    ax[0, 0].legend(fontsize=9, loc="best")
    plt.suptitle(f"CYGNO correction {ver} on toy MC (key SIM: α = {SIM_KEY[0]}, λ = {SIM_KEY[1]:g})", fontsize=13)
    plt.tight_layout(rect=(0, 0, 1, 0.96)); plt.savefig(fname, dpi=90); plt.savefig(Path(fname).with_suffix(".pdf"), dpi=90); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="results/v47_run1/best_model.pt")
    p.add_argument("--z", type=float, nargs="+", default=[5.0, 25.0, 46.5])
    p.add_argument("--cond", nargs="+", default=list(CONDS), choices=list(CONDS))
    p.add_argument("--nrep", type=int, default=24)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--outdir", default="plot/report/conditions")
    p.add_argument("--no-gallery", action="store_true", help="solo metriche e riepilogo")
    a = p.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    model = load_transport_model(a.model); ver = model.model_version
    res = {}
    for z in a.z:
        rng = np.random.default_rng(a.seed)
        sims = {n: np.stack([gen(c, z, rng) for _ in range(a.nrep)]) for n, c in CASES}   # stessi SIM per tutte le condizioni
        for cname in a.cond:
            P, T, H = CONDS[cname]; store = {}
            for n, _ in CASES:
                cors = correct(model, sims[n], z, CONDS[cname], a.seed)
                store[n] = (None, None, sims[n], cors)
                m = metrics(sims[n], cors); res[f"{cname}|{z}|{n}"] = m
                print(f"z={z:5.1f} {cname:9s} {n:15s} I {m['I'][0]:.3f}±{m['I'][1]:.3f}  "
                      f"Δσ² {m['dw2'][0]:+6.2f}±{m['dw2'][1]:.2f}  Δext {m['dext'][0]:+5.2f}±{m['dext'][1]:.2f}", flush=True)
            if not a.no_gallery:
                title = (f"Correction {ver}   ·   data cond.: P = {P:.3f} bar, T = {T:.1f} °C, H = {H:.2f} ppk  [{LABEL[cname]}]"
                         f"   ·   z = {z:g} cm\n"
                         f"key SIM: α = {SIM_KEY[0]}, λ = {SIM_KEY[1]:g}   ·   Fixed z tracks   ·   "
                         f"area {SIZE}x{SIZE}, dashed square = 64x64 training window")
                f = draw_gallery(store, [n for n, _ in CASES], ver, f"{a.outdir}/toys_{cname}_z{z:g}.png", title)
                print("  ->", f, flush=True)
    json.dump(res, open(f"{a.outdir}/metrics.json", "w"), indent=1)
    summary_plot(res, a.z, a.cond, ver, f"{a.outdir}/summary.png")
    print("riepilogo:", f"{a.outdir}/summary.png")


if __name__ == "__main__":
    main()
