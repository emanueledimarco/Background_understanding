#!/usr/bin/env python
"""
Validazione della correzione su una simulazione ricostruita (es. alfa del Po218 dal catodo).

Legge il tree originale (Events) e il friend scritto da application.correct_tree e produce:
  <outdir>/<tag>_tracks.png    panoramica: posizione dei cluster selezionati sulla camera + 12 tracce SIM
  <outdir>/<tag>_gallery.png   galleria SIM | CORR | CORR-SIM | profilo lungo l'asse (come per i toy MC)
  <outdir>/<tag>_profiles.png  profili medi lungo/attraverso la traccia e distribuzioni per cluster
                               (luce CORR/SIM, Δ rms trasverso, Δ estensione)

uso (da CygnoCorrections):
  python -m application.correct_tree reco_LIMEQFpo218_CATODO_3D.root --model results/v47_run1/best_model.pt \
      --sim-cond 50 0.0209 1350 --data-cond 0.910 21.3 1.35 --min-integral 1e4 -o po218_corr.root
  python results/alpha_tests/plot_alpha_correction.py reco_LIMEQFpo218_CATODO_3D.root po218_corr.root \
      --tag po218 [--min-integral 1e4] [--alpha-integral 2e5]

Coordinate: quelle del tree originale (sistema della SIM).
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import uproot
from matplotlib.ticker import AutoMinorLocator

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "toy_tests"))
from plot_toys import RAINBOW, ROOT_RC  # noqa: E402

THR = 1.5
C_SIM, C_COR = "#0000CC", "#CC0000"


def load(reco, friend, min_integral):
    o = uproot.open(reco)["Events"].arrays(
        ["event", "nSc", "sc_redpixIdx", "redpix_ix", "redpix_iy", "redpix_iz", "sc_integral", "sc_length",
         "sc_xmean", "sc_ymean"], library="np")
    ff = uproot.open(friend)
    f = ff["Friend"].arrays(["sc_redpixIdx_corr", "redpix_ix_corr", "redpix_iy_corr", "redpix_iz_corr",
                             "sc_corrected"], library="np")
    info = json.loads(str(ff["correction_info"])) if "correction_info" in ff else {}
    out = []
    for ev in range(len(o["nSc"])):
        idx, idc, fl = o["sc_redpixIdx"][ev], f["sc_redpixIdx_corr"][ev], f["sc_corrected"][ev]
        for isc in range(int(o["nSc"][ev])):
            if fl[isc] != 1 or o["sc_integral"][ev][isc] < min_integral:
                continue
            s = int(idx[isc]); nx = idx[idx > s]; e = int(nx.min()) if len(nx) else len(o["redpix_ix"][ev])
            sc = int(idc[isc]); nxc = idc[idc > sc]; ec = int(nxc.min()) if len(nxc) else len(f["redpix_ix_corr"][ev])
            sim = np.stack([o["redpix_ix"][ev][s:e], o["redpix_iy"][ev][s:e], o["redpix_iz"][ev][s:e]], 1)
            cor = np.stack([f["redpix_ix_corr"][ev][sc:ec], f["redpix_iy_corr"][ev][sc:ec], f["redpix_iz_corr"][ev][sc:ec]], 1)
            out.append(dict(ev=int(o["event"][ev]), isc=isc, I=float(o["sc_integral"][ev][isc]),
                            L=float(o["sc_length"][ev][isc]), sim=sim.astype(float), cor=cor.astype(float)))
    return out, info


def axis_frame(pix):
    """Centroide e asse principale (pesi q > THR), orientato con la meta' piu' luminosa a u > 0 (Bragg)."""
    x, y, q = pix.T
    w = np.where(q > THR, q, 0.0); W = w.sum()
    xm, ym = (w * x).sum() / W, (w * y).sum() / W
    dx, dy = x - xm, y - ym
    cov = np.array([[(w * dx * dx).sum(), (w * dx * dy).sum()], [(w * dx * dy).sum(), (w * dy * dy).sum()]]) / W
    a = np.linalg.eigh(cov)[1][:, 1]
    u = dx * a[0] + dy * a[1]
    if (w * (u > 0)).sum() < (w * (u < 0)).sum():
        a = -a
    return xm, ym, a


def uv(pix, frame):
    xm, ym, a = frame
    dx, dy = pix[:, 0] - xm, pix[:, 1] - ym
    return dx * a[0] + dy * a[1], -dx * a[1] + dy * a[0]


def stats(pix, frame):
    u, v = uv(pix, frame); q = pix[:, 2]
    w = np.where(q > THR, q, 0.0); W = w.sum()
    o = np.argsort(u); cw = np.cumsum(w[o]) / W
    q02, q98 = np.interp([0.02, 0.98], cw, u[o])
    vm = (w * v).sum() / W
    return dict(I=float(q.sum()), latrms=float(np.sqrt((w * (v - vm) ** 2).sum() / W)), ext=float(q98 - q02), u98=float(q98))


def image(pix, x0, y0, n):
    img = np.zeros((n, n))
    x = np.round(pix[:, 0] - x0).astype(int); y = np.round(pix[:, 1] - y0).astype(int)
    ok = (x >= 0) & (x < n) & (y >= 0) & (y < n)
    np.add.at(img, (y[ok], x[ok]), pix[ok, 2])
    return img


def box(c, margin=10):
    p = np.vstack([c["sim"][:, :2], c["cor"][:, :2]])
    lo, hi = p.min(0), p.max(0)
    n = int(max(hi - lo) + 2 * margin)
    ctr = 0.5 * (lo + hi)
    return int(ctr[0] - n / 2), int(ctr[1] - n / 2), n


def titles(ax, xt, yt):
    ax.set_xlabel(xt, loc="right"); ax.set_ylabel(yt, loc="top")


def colz(fig, ax, img, x0, y0, n, vmin, vmax, cmap=RAINBOW):
    h = ax.imshow(img, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax, extent=(x0, x0 + n, y0, y0 + n),
                  interpolation="nearest")
    cb = fig.colorbar(h, ax=ax, fraction=0.046, pad=0.02); cb.ax.tick_params(direction="in", labelsize=8)
    titles(ax, "x [px]", "y [px]")


def key_line(info):
    if not info:
        return ""
    s, d = info.get("sim_cond", [None] * 3), info.get("data_cond", [None] * 4)
    zsrc = f"z da {info['z_branch']}" if info.get("z_branch") else f"z = {s[0]:g} cm"
    return (f"correzione {info.get('model_version', '?')}   ·   chiave SIM: {zsrc}, α = {s[1]}, λ = {s[2]:g}   ·   "
            f"chiave dati: P = {d[1]:.3f} bar, T = {d[2]:.1f} °C, H = {d[3]:.2f}")


def plot_tracks(cl, info, out, ntr=12):
    sel = sorted(cl, key=lambda c: -c["I"])[:ntr]
    fig = plt.figure(figsize=(22, 11))
    gs = fig.add_gridspec(3, 6, width_ratios=[1.6, 1.6, 1, 1, 1, 1])
    A = fig.add_subplot(gs[:, :2])
    xm = np.array([c["sim"][:, 0].mean() for c in cl]); ym = np.array([c["sim"][:, 1].mean() for c in cl])
    I = np.array([c["I"] for c in cl])
    for c in cl:
        p = c["sim"][c["sim"][:, 2] > THR]
        A.scatter(p[:, 0], p[:, 1], s=0.3, c=np.log10(p[:, 2]), cmap=RAINBOW, vmin=0.2, vmax=2.5, rasterized=True)
    for k, c in enumerate(sel):
        A.annotate(str(k + 1), (c["sim"][:, 0].mean(), c["sim"][:, 1].mean()), fontsize=9, weight="bold",
                   xytext=(6, 6), textcoords="offset points")
    A.set_xlim(0, 2304); A.set_ylim(0, 2304); A.set_aspect("equal")
    A.set_title(f"{len(cl)} cluster con integrale > soglia (pixel > {THR}); numeri = tracce a destra", fontsize=11)
    titles(A, "x [px]", "y [px]")
    for k, c in enumerate(sel):
        ax = fig.add_subplot(gs[k // 4, 2 + k % 4])
        x0, y0, n = box(c)
        im = image(c["sim"], x0, y0, n)
        colz(fig, ax, im, x0, y0, n, 1e-3, im.max())
        ax.set_title(f"{k + 1}: ev {c['ev']}  I = {c['I'] / 1e3:.0f}k  L = {c['L']:.0f} px", fontsize=9)
        ax.tick_params(labelsize=7)
    fig.suptitle("Tracce SIM selezionate   ·   " + key_line(info).split("   ·   ")[1] if info else "Tracce SIM selezionate", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(out, dpi=80); plt.close(fig)


def plot_gallery(cl, info, out, nrow=6):
    srt = sorted(cl, key=lambda c: -c["I"])
    sel = [srt[int(i)] for i in np.linspace(0, len(srt) - 1, nrow)]   # dalle alfa intere ai frammenti
    fig, ax = plt.subplots(nrow, 4, figsize=(19, 4 * nrow), squeeze=False)
    for i, c in enumerate(sel):
        x0, y0, n = box(c)
        s, k = image(c["sim"], x0, y0, n), image(c["cor"], x0, y0, n)
        vmax = max(s.max(), k.max())
        for j, (im, lab) in enumerate(((s, "SIM"), (k, f"CORR {info.get('model_version', '')}"))):
            colz(fig, ax[i, j], im, x0, y0, n, 1e-3, vmax)
            ax[i, j].set_title(f"ev {c['ev']} cl {c['isc']}: {lab}", fontsize=10)
        d = np.ma.masked_where((s == 0) & (k == 0), k - s); m = max(np.abs(d).max(), 1e-6)
        colz(fig, ax[i, 2], d, x0, y0, n, -m, m)
        ax[i, 2].set_title("CORR - SIM", fontsize=10)
        fr = axis_frame(c["sim"])
        us, _ = uv(c["sim"], fr); uc, _ = uv(c["cor"], fr)
        e = np.arange(np.floor(us.min()) - 6, np.ceil(us.max()) + 8, 4.0)
        hs = np.histogram(us, e, weights=c["sim"][:, 2])[0]; hc = np.histogram(uc, e, weights=c["cor"][:, 2])[0]
        A = ax[i, 3]
        A.stairs(hs, e, color=C_SIM, lw=1.6, label="SIM"); A.stairs(hc, e, color=C_COR, lw=1.6, label="CORR")
        A.set_xlim(e[0], e[-1]); A.set_ylim(0, None)
        ss, sk = stats(c["sim"], fr), stats(c["cor"], fr)
        A.set_title(f"profilo lungo l'asse   CORR/SIM = {sk['I'] / ss['I']:.3f}", fontsize=10)
        titles(A, "u [px]  (Bragg a destra)", "luce / 4 px")
        A.legend(fontsize=9, loc="upper left"); A.xaxis.set_minor_locator(AutoMinorLocator(5))
    fig.suptitle("SIM vs corretto, simulazione ricostruita\n" + key_line(info), fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.975)); fig.savefig(out, dpi=80); plt.close(fig)


def plot_profiles(cl, info, out, alpha_I):
    al = [c for c in cl if c["I"] >= alpha_I]
    eu = np.arange(-400, 41, 4.0); ev_ = np.arange(-40, 41, 1.0)
    PU, PV, R = {"s": [], "c": []}, {"s": [], "c": []}, []
    for c in al:
        fr = axis_frame(c["sim"])
        ss, sk = stats(c["sim"], fr), stats(c["cor"], fr)
        R.append((sk["I"] / ss["I"], sk["latrms"] - ss["latrms"], sk["ext"] - ss["ext"], ss["latrms"], ss["ext"]))
        for key, p in (("s", c["sim"]), ("c", c["cor"])):
            u, v = uv(p, fr); u = u - ss["u98"]          # u = 0 alla fine della traccia (dopo il Bragg)
            vm = np.average(uv(c["sim"], fr)[1], weights=np.where(c["sim"][:, 2] > THR, c["sim"][:, 2], 0))
            PU[key].append(np.histogram(u, eu, weights=p[:, 2])[0])
            PV[key].append(np.histogram(v - vm, ev_, weights=p[:, 2])[0])
    R = np.array(R)
    plt.rcParams.update(ROOT_RC)
    fig, ax = plt.subplots(1, 5, figsize=(26, 5.6))
    for A, P, e, xl, yl in ((ax[0], PU, eu, "u - u(98%) [px]", "luce / 4 px"),
                            (ax[1], PV, ev_, "v [px]", "luce / px")):
        for key, col, lab in (("s", C_SIM, "SIM"), ("c", C_COR, f"CORR {info.get('model_version', '')}")):
            mu = np.mean(P[key], 0); er = np.std(P[key], 0) / np.sqrt(len(P[key]))
            A.stairs(mu, e, color=col, lw=1.6, label=lab)
            A.errorbar(0.5 * (e[1:] + e[:-1]), mu, yerr=er, fmt="none", ecolor=col, elinewidth=1)
        A.set_xlim(e[0], e[-1]); A.set_ylim(0, None); titles(A, xl, yl); A.legend(fontsize=9, loc="upper left")
    ax[0].set_title(f"profilo longitudinale medio ({len(al)} alfa, allineate alla fine)", fontsize=11)
    ax[1].set_title("profilo trasverso medio", fontsize=11)
    for A, col, xl, ref in ((ax[2], 0, "luce CORR / SIM", 1.0), (ax[3], 1, "Δ rms trasverso [px]", 0.0),
                            (ax[4], 2, "Δ estensione 2-98% [px]", 0.0)):
        x = R[:, col]; lo, hi = np.percentile(x, [0, 100]); pad = 0.1 * (hi - lo + 1e-6)
        A.hist(x, bins=np.linspace(min(lo, ref) - pad, max(hi, ref) + pad, 25), histtype="step", color="k", lw=1.6)
        A.axvline(ref, color="k", ls="--", lw=0.8)
        A.set_title(f"media {x.mean():+.3f} ± {x.std() / np.sqrt(len(x)):.3f}" if col else
                    f"media {x.mean():.3f} ± {x.std() / np.sqrt(len(x)):.3f}", fontsize=11)
        titles(A, xl, "cluster")
    fig.suptitle(f"Alfa (integrale ≥ {alpha_I:.0e}): SIM vs corretto   ·   " + key_line(info), fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(out, dpi=80); plt.close(fig)
    return R


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("reco"); p.add_argument("friend")
    p.add_argument("--tag", default="sim")
    p.add_argument("--outdir", default="plot/report/alpha")
    p.add_argument("--min-integral", type=float, default=1e4, help="selezione dei cluster per tracce e galleria")
    p.add_argument("--alpha-integral", type=float, default=2e5, help="soglia per i profili medi (alfa intere)")
    a = p.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    plt.rcParams.update(ROOT_RC)
    cl, info = load(a.reco, a.friend, a.min_integral)
    print(f"{len(cl)} cluster corretti con integrale >= {a.min_integral:g}; {sum(c['I'] >= a.alpha_integral for c in cl)} alfa")
    plot_tracks(cl, info, f"{a.outdir}/{a.tag}_tracks.png")
    plot_gallery(cl, info, f"{a.outdir}/{a.tag}_gallery.png")
    R = plot_profiles(cl, info, f"{a.outdir}/{a.tag}_profiles.png", a.alpha_integral)
    print(f"alfa: luce CORR/SIM {R[:, 0].mean():.3f}, Δrms trasv {R[:, 1].mean():+.2f} px (SIM {R[:, 3].mean():.2f}), "
          f"Δestensione {R[:, 2].mean():+.2f} px (SIM {R[:, 4].mean():.1f})")
    print("figure in", a.outdir)


if __name__ == "__main__":
    main()
