"""Galleria dei toy corretti.

uso (da CygnoCorrections):
    python results/toy_tests/plot_toys.py v47          # stile originale (viridis)
    python results/toy_tests/plot_toys.py v47 root     # paletta rainbow + plot 1D in stile ROOT

draw_gallery() e' usata anche da gallery_conditions.py (gallerie per condizione dei dati e z).
"""
import sys, pickle, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import AutoMinorLocator
from pathlib import Path

# kRainBow (palette 55) di TColor::SetPalette
_r = [0, 5, 15, 35, 102, 196, 208, 199, 110]
_g = [0, 48, 124, 192, 206, 226, 97, 16, 0]
_b = [99, 142, 198, 201, 90, 22, 13, 8, 2]
RAINBOW = LinearSegmentedColormap.from_list("kRainBow", np.array([_r, _g, _b]).T / 255.0, N=255)
RAINBOW.set_under("white"); RAINBOW.set_bad("white")   # come COLZ: i bin vuoti non si colorano
ROOT_RC = {
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "axes.linewidth": 1.0, "axes.titlesize": 11, "axes.titlelocation": "left", "axes.labelsize": 11,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 7, "ytick.major.size": 7, "xtick.minor.size": 3.5, "ytick.minor.size": 3.5,
    "xtick.minor.visible": True, "ytick.minor.visible": True,
    "legend.frameon": True, "legend.fancybox": False, "legend.edgecolor": "black", "legend.framealpha": 1.0,
}


def axinfo(img):
    H, W = img.shape; yy, xx = np.mgrid[0:H, 0:W]; w = np.where(img > 1.5, img, 0); I = w.sum()
    xm, ym = (w * xx).sum() / I, (w * yy).sum() / I
    c = np.cov(np.stack([xx.ravel(), yy.ravel()]), aweights=w.ravel() + 1e-12); ev, V = np.linalg.eigh(c); a = V[:, 1]
    return xm, ym, a


def _titles(ax, xt, yt):
    # titoli degli assi allineati alla fine dell'asse, come in ROOT
    ax.set_xlabel(xt, loc="right"); ax.set_ylabel(yt, loc="top")


def draw_gallery(store, names, ver, out, title, root=True, dpi=None):
    """store[n] = (_, _, sims, cors); una riga per caso: SIM, CORR, CORR-SIM, profilo lungo l'asse."""
    if root:
        plt.rcParams.update(ROOT_RC); cmap, cmap_d, c_sim, c_cor = RAINBOW, RAINBOW, "#0000CC", "#CC0000"
    else:
        cmap, cmap_d, c_sim, c_cor = "viridis", "RdBu_r", "C0", "C1"
    fig, ax = plt.subplots(len(names), 4, figsize=(19 if root else 17, 4 * len(names)), squeeze=False)
    for i, n in enumerate(names):
        _, _, sims, cors = store[n]
        s, c = np.clip(sims[0], 0, None), cors[0]
        xm, ym, a = axinfo(s); half = 75 if "L=1" in n or "L=8" in n else 34
        x0, y0 = int(xm) - half, int(ym) - half
        sl = (slice(y0, y0 + 2 * half), slice(x0, x0 + 2 * half))
        vmax = max(s[sl].max(), c[sl].max())
        ext = (x0, x0 + 2 * half, y0, y0 + 2 * half) if root else None
        for j, (im, lab) in enumerate(((s, "SIM toy"), (c, f"CORR {ver}"))):
            h = ax[i, j].imshow(im[sl], origin="lower", cmap=cmap, vmin=(1e-3 if root else 0), vmax=vmax,
                                extent=ext, interpolation="nearest")
            ax[i, j].set_title(f"{n}: {lab}", fontsize=10)
            if root:
                cb = fig.colorbar(h, ax=ax[i, j], fraction=0.046, pad=0.02); cb.ax.tick_params(direction="in", labelsize=8)
                _titles(ax[i, j], "x [px]", "y [px]")
            if half > 34:
                ox, oy = (x0, y0) if root else (0, 0)
                ax[i, j].add_patch(plt.Rectangle((ox + half - 32, oy + half - 32), 64, 64, fill=False,
                                                 ec=("k" if root else "r"), ls="--", lw=1))
        d = (c - s)[sl]; m = max(np.abs(d).max(), 1e-6)
        if root: d = np.ma.masked_where((s[sl] == 0) & (c[sl] == 0), d)   # pixel vuoti in bianco
        h = ax[i, 2].imshow(d, origin="lower", cmap=cmap_d, vmin=-m, vmax=m, extent=ext, interpolation="nearest")
        ax[i, 2].set_title("CORR - SIM", fontsize=10)
        if root:
            cb = fig.colorbar(h, ax=ax[i, 2], fraction=0.046, pad=0.02); cb.ax.tick_params(direction="in", labelsize=8)
            _titles(ax[i, 2], "x [px]", "y [px]")
        # profilo lungo l'asse, mediato sulle realizzazioni
        H, W = s.shape; yy, xx = np.mgrid[0:H, 0:W]
        pu_s, pu_c = [], []
        e = np.arange(-1.2 * half, 1.2 * half + 2, 2.0)
        for ss, cc in zip(sims, cors):
            ss = np.clip(ss, 0, None); xm, ym, a = axinfo(ss)
            u = (xx - xm) * a[0] + (yy - ym) * a[1]
            ps = np.histogram(u.ravel(), e, weights=ss.ravel())[0]; pc = np.histogram(u.ravel(), e, weights=cc.ravel())[0]
            if ps[: len(ps) // 2].sum() > ps[len(ps) // 2:].sum(): ps, pc = ps[::-1], pc[::-1]
            pu_s.append(ps); pu_c.append(pc)
        cen = 0.5 * (e[1:] + e[:-1]); A = ax[i, 3]; nt = len(pu_s)
        if root:
            for p, col, lab in ((pu_s, c_sim, "SIM toy"), (pu_c, c_cor, f"CORR {ver}")):
                mu, err = np.mean(p, 0), np.std(p, 0) / np.sqrt(nt)
                A.stairs(mu, e, color=col, lw=1.6, label=lab)
                A.errorbar(cen, mu, yerr=err, fmt="none", ecolor=col, elinewidth=1.0, capsize=0)
            A.set_xlim(e[0], e[-1]); A.set_ylim(0, None)
            _titles(A, "u [px]", "luce / 2 px")
            A.legend(fontsize=9, loc="upper left", borderpad=0.6, handlelength=1.8)
            A.xaxis.set_minor_locator(AutoMinorLocator(5)); A.yaxis.set_minor_locator(AutoMinorLocator(5))
        else:
            A.plot(cen, np.mean(pu_s, 0), "C0-", label="SIM toy"); A.plot(cen, np.mean(pu_c, 0), "C1-", label="CORR")
            A.legend(fontsize=8); A.set_xlabel("px lungo l'asse")
        A.set_title(f"longitudinal light profile (avg. {nt} toys)", fontsize=10)
        if half > 34: [A.axvline(v, color=("k" if root else "r"), ls="--", lw=0.8) for v in (-32, 32)]
    nl = title.count("\n") + 1
    plt.suptitle(title, fontsize=(13 if root else 12))
    plt.tight_layout(rect=(0, 0, 1, 1 - 0.012 * nl if root else 1))
    plt.savefig(out, dpi=dpi or (90 if root else 70));
    plt.savefig(Path(out).with_suffix(".pdf"), dpi=dpi or (90 if root else 70));
    plt.close(fig)
    return out


if __name__ == "__main__":
    sys.path.insert(0, "results/toy_tests")
    TAG = sys.argv[1] if len(sys.argv) > 1 else "v47"   # es. v46, v47
    ROOT = len(sys.argv) > 2 and sys.argv[2] == "root"
    store = pickle.load(open(f"results/toy_tests/toy_store_{TAG}.pkl", "rb"))
    VER = TAG[:2] + "." + TAG[2:]
    names = ["Fe55 z=25", "MIP L=100", "Bragg L=120", "Bragg L=120 x5", "NR-like L=6", "curve L=80"]
    box = "nero tratteggiato" if ROOT else "rosso"
    draw_gallery(store, names, VER, f"plot/report/toy_{TAG}_gallery{'_root' if ROOT else ''}.png",
                 f"Correzione {VER} su toy MC (tela 256x256; riquadro {box} = finestra 64x64 del training)", root=ROOT)
