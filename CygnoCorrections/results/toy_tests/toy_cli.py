#!/usr/bin/env python
"""
Toy MC interattivo: genera cluster toy "tipo SIM", applica la correzione e
misura cosa cambia (luce, larghezza trasversa, estensione lungo l'asse, picco).

Esempi (dalla cartella CygnoCorrections, dopo source ~/cernbox/scripts/cygno_env_py315.sh):

  # traccia MIP di 150 px a z=40 cm
  python results/toy_tests/toy_cli.py --kind mip --length 150 --z 40

  # picco di Bragg molto denso, condizioni dei dati diverse, con figura
  python results/toy_tests/toy_cli.py --kind bragg --length 120 --light-per-px 1500 \
      --bragg-ratio 6 --P 0.92 --T 24 --H 3 --plot plot/report/toy_bragg.png

  # rinculo nucleare corto e denso, confronto con il ritaglio 64x64 del training
  python results/toy_tests/toy_cli.py --kind dense --length 6 --light-per-px 5000 --crop64

  # stesso caso con due modelli
  python results/toy_tests/toy_cli.py --kind bragg --model results/v46_run1/best_model.pt results/v47_run1/best_model.pt

  # scansione di un parametro (stampa una riga per valore)
  python results/toy_tests/toy_cli.py --kind mip --length 100 --scan light-per-px 20 60 200 1000

Tipi: spot (55Fe), mip (dE/dx costante), bragg (dE/dx crescente fino al picco
finale, rapporto picco/inizio = --bragg-ratio), dense (= bragg corto),
curved (arco con deflessione totale --curvature rad).
Le metriche sono medie su --nrep realizzazioni; Δσ² = varianza trasversa
CORR - SIM [px²] (pesi = carica > --thr), estensione = quantili 2-98% lungo l'asse.
"""
import torch  # PRIMA di scipy/toys: l'ordine inverso puo' dare segfault (OpenMP)
import argparse
import os
import sys

import numpy as np
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
sys.path.insert(0, HERE)
import toys  # noqa: E402
from training.apply_correction import load_transport_model  # noqa: E402

IMAGE_CENTER = 1152.0


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", nargs="+", default=["results/v46_run1/best_model.pt"], help="uno o piu' checkpoint")
    p.add_argument("--kind", default="bragg", choices=["spot", "mip", "bragg", "dense", "curved"])
    p.add_argument("--length", type=float, default=120.0, help="lunghezza della traccia [px]")
    p.add_argument("--light-per-px", type=float, default=300.0, help="luce media per px di traccia [conteggi]")
    p.add_argument("--light", type=float, default=11000.0, help="luce totale dello spot (--kind spot)")
    p.add_argument("--bragg-ratio", type=float, default=4.0, help="dE/dx al picco / dE/dx all'inizio")
    p.add_argument("--curvature", type=float, default=2.0, help="deflessione totale [rad] (--kind curved)")
    p.add_argument("--angle", type=float, default=None, help="angolo della traccia [rad]; default casuale")
    p.add_argument("--z", type=float, default=25.0, help="distanza di deriva [cm]")
    p.add_argument("--diff2", type=float, default=None, help="pendenza diffusione SIM [px²/cm] (default toys.D2)")
    p.add_argument("--sim-key", type=float, nargs=2, default=[0.0214, 1450.0], metavar=("ALPHA", "LAMBDA"))
    p.add_argument("--P", type=float, default=0.909, help="pressione dati [bar]")
    p.add_argument("--T", type=float, default=21.4, help="temperatura dati [°C]")
    p.add_argument("--H", type=float, default=1.5, help="umidita' dati")
    p.add_argument("--r-pos", type=float, default=300.0, help="distanza dal centro dell'immagine [px] (ottica)")
    p.add_argument("--canvas", type=int, default=0, help="lato della tela [px]; 0 = adattivo (traccia + 2x24 px)")
    p.add_argument("--crop64", action="store_true", help="confronta anche la correzione fatta sul ritaglio 64x64")
    p.add_argument("--no-noise", action="store_true", help="toy senza rumore (segnale atteso con footprint)")
    p.add_argument("--nrep", type=int, default=24)
    p.add_argument("--thr", type=float, default=1.5, help="soglia sui pixel per i momenti")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--scan", nargs="+", default=None, metavar="PARAM V",
                   help="scansione: nome di un'opzione (es. light-per-px, z, length, P) seguito dai valori")
    p.add_argument("--plot", default=None, help="salva una figura (prima realizzazione + profili medi)")
    return p.parse_args()


def generate(a, rng):
    if a.diff2 is not None:
        toys.D2 = a.diff2
    if a.kind == "spot":
        pts, w, L, total = np.zeros((1, 2)), np.ones(1), 0.0, a.light
    else:
        kw = dict(angle=rng.uniform(0, np.pi) if a.angle is None else a.angle)
        if a.kind == "mip":
            kw["dedx"] = "flat"
        elif a.kind in ("bragg", "dense"):
            kw.update(dedx="bragg", bragg_ratio=a.bragg_ratio)
        else:
            kw.update(dedx="flat", curvature=a.curvature)
        pts, w = toys.track_points(a.length, **kw)
        L, total = a.length, a.light_per_px * a.length
    size = a.canvas or int(np.ceil((L + 2 * 24 + 4 * np.sqrt(toys.SIG0_2 + toys.D2 * a.z)) / 16) * 16)
    size = max(size, 64)
    obs, S = toys.render(pts, w * total, toys.SIG0_2 + toys.D2 * a.z, size, rng=rng, noise=not a.no_noise)
    return obs, S


@torch.no_grad()
def correct(model, imgs, a):
    B = imgs.shape[0]
    x = torch.as_tensor(imgs, dtype=torch.float32).unsqueeze(1)
    sc = torch.tensor([[a.z, *a.sim_key]] * B, dtype=torch.float32)
    dc = torch.tensor([[a.z, a.P, a.T, a.H]] * B, dtype=torch.float32)
    pos = torch.tensor([[IMAGE_CENTER + a.r_pos, IMAGE_CENTER]] * B)
    return F.relu(model(x, sc, dc, None, sim_pos=pos)["pred_images"])[:, 0].numpy()


def moments(img, thr, axis=None):
    H, W = img.shape
    yy, xx = np.mgrid[0:H, 0:W]
    w = np.where(img > thr, img, 0.0)
    I = w.sum()
    xm, ym = (w * xx).sum() / I, (w * yy).sum() / I
    c = np.cov(np.stack([xx.ravel(), yy.ravel()]), aweights=w.ravel() + 1e-12)
    if axis is None:
        axis = np.linalg.eigh(c)[1][:, 1]
    u = (xx - xm) * axis[0] + (yy - ym) * axis[1]
    v = -(xx - xm) * axis[1] + (yy - ym) * axis[0]
    o = np.argsort(u.ravel())
    cw = np.cumsum(w.ravel()[o]) / I
    q02, q98 = np.interp([0.02, 0.98], cw, u.ravel()[o])
    return dict(I=float(np.clip(img, 0, None).sum()), var_w=float((w * v * v).sum() / I),
                ext=float(q98 - q02), axis=axis, u=u, xm=xm, ym=ym, peak=float(img.max()))


def crop64(img):
    c = img.shape[0] // 2
    return img[c - 32:c + 32, c - 32:c + 32]


def summarize(sims, cors, a):
    r = dict(I=[], dw=[], de=[], pk=[])
    for s, c in zip(sims, cors):
        s0 = np.clip(s, 0, None)
        if (s0 > a.thr).sum() < 3 or (c > a.thr).sum() < 3:
            continue  # cluster sotto soglia (nessun footprint): non misurabile
        ms = moments(s0, a.thr)
        mc = moments(c, a.thr, axis=ms["axis"])
        r["I"].append(mc["I"] / ms["I"])
        r["dw"].append(mc["var_w"] - ms["var_w"])
        r["de"].append(mc["ext"] - ms["ext"])
        r["pk"].append(mc["peak"] / max(ms["peak"], 1e-6))
    if not r["I"]:
        return None
    return {k: (float(np.mean(v)), float(np.std(v) / np.sqrt(len(v)))) for k, v in r.items()}


def fmt(r):
    if r is None:
        return "nessun cluster misurabile (segnale sotto la soglia del footprint)"
    return (f"I corr/sim {r['I'][0]:.3f}±{r['I'][1]:.3f}   Δσ²_trasv {r['dw'][0]:+6.2f}±{r['dw'][1]:.2f} px²   "
            f"Δestensione {r['de'][0]:+6.2f}±{r['de'][1]:.2f} px   picco corr/sim {r['pk'][0]:.3f}")


def run_once(a, models, label=""):
    rng = np.random.default_rng(a.seed)
    sims = np.stack([generate(a, rng)[0] for _ in range(a.nrep)])
    out = {}
    for path, m in models.items():
        torch.manual_seed(a.seed)
        cors = correct(m, sims, a)
        res = summarize(sims, cors, a)
        tag = os.path.basename(os.path.dirname(path)) or path
        print(f"{label}[{tag} {m.model_version}] tela {sims.shape[-1]}  {fmt(res)}", flush=True)
        if a.crop64 and sims.shape[-1] > 64:
            sc = np.stack([crop64(s) for s in sims])
            torch.manual_seed(a.seed)
            cc = correct(m, sc, a)
            full_c = np.stack([crop64(c) for c in cors])
            lost = 1 - np.clip(sc, 0, None).sum((1, 2)) / np.clip(sims, 0, None).sum((1, 2))
            d_int = cc.sum((1, 2)) / full_c.sum((1, 2)) - 1
            print(f"{label}    ritaglio 64x64: luce SIM fuori finestra {lost.mean():.1%}; "
                  f"corr(ritaglio)/corr(tela) nella finestra {d_int.mean():+.1%}", flush=True)
        out[path] = (sims, cors)
    return out


def plot(a, results, fname):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(results)
    fig, ax = plt.subplots(n, 4, figsize=(17, 4.2 * n), squeeze=False)
    for i, (path, (sims, cors)) in enumerate(results.items()):
        s, c = np.clip(sims[0], 0, None), cors[0]
        vmax = max(s.max(), c.max())
        for j, (im, lab) in enumerate(((s, "SIM toy"), (c, f"CORR {os.path.basename(os.path.dirname(path))}"))):
            ax[i, j].imshow(im, origin="lower", vmin=0, vmax=vmax)
            ax[i, j].set_title(lab, fontsize=10)
            h = im.shape[0] // 2
            if im.shape[0] > 64:
                ax[i, j].add_patch(plt.Rectangle((h - 32, h - 32), 64, 64, fill=False, ec="r", ls="--"))
        d = c - s
        mm = np.abs(d).max()
        ax[i, 2].imshow(d, origin="lower", cmap="RdBu_r", vmin=-mm, vmax=mm)
        ax[i, 2].set_title("CORR - SIM", fontsize=10)
        half = sims.shape[-1] // 2
        e = np.arange(-half, half + 2, 2.0)
        ps, pc = [], []
        for ss, cc in zip(sims, cors):
            ss = np.clip(ss, 0, None)
            ms = moments(ss, a.thr)
            hs = np.histogram(ms["u"].ravel(), e, weights=ss.ravel())[0]
            hc = np.histogram(ms["u"].ravel(), e, weights=cc.ravel())[0]
            if hs[: len(hs) // 2].sum() > hs[len(hs) // 2:].sum():
                hs, hc = hs[::-1], hc[::-1]
            ps.append(hs)
            pc.append(hc)
        cen = 0.5 * (e[1:] + e[:-1])
        ax[i, 3].plot(cen, np.mean(ps, 0), label="SIM toy")
        ax[i, 3].plot(cen, np.mean(pc, 0), label="CORR")
        ax[i, 3].set_xlabel("px lungo l'asse")
        ax[i, 3].set_title(f"profilo medio ({a.nrep} toy)", fontsize=10)
        ax[i, 3].legend(fontsize=8)
    plt.suptitle(f"{a.kind} L={a.length:g} luce/px={a.light_per_px:g} z={a.z:g}  dati (P,T,H)=({a.P},{a.T},{a.H})")
    plt.tight_layout()
    os.makedirs(os.path.dirname(fname) or ".", exist_ok=True)
    plt.savefig(fname, dpi=70)
    print("figura:", fname)


def main():
    a = parse()
    models = {p: load_transport_model(p) for p in a.model}
    for p, m in models.items():
        print(f"modello {p}: {m.model_version}")
    if a.scan:
        name, vals = a.scan[0].replace("-", "_"), a.scan[1:]
        if not hasattr(a, name):
            sys.exit(f"--scan: opzione sconosciuta '{a.scan[0]}'")
        for v in vals:
            setattr(a, name, type(getattr(a, name) if getattr(a, name) is not None else 0.0)(v))
            run_once(a, models, label=f"{a.scan[0]}={v:>8s}  ")
        return
    res = run_once(a, models)
    if a.plot:
        plot(a, res, a.plot)


if __name__ == "__main__":
    main()
