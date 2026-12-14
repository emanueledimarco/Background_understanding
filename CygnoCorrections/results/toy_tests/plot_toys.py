import sys, pickle, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "results/toy_tests")
store = pickle.load(open("/private/tmp/claude-501/s/435577563897/scratchpad/toy_store.pkl", "rb"))
names = ["Fe55 z=25", "MIP L=100", "Bragg L=120", "Bragg L=120 x5", "denso L=6 (NR)", "curva L=80"]
fig, ax = plt.subplots(len(names), 4, figsize=(17, 4 * len(names)))
def axinfo(img):
    H, W = img.shape; yy, xx = np.mgrid[0:H, 0:W]; w = np.where(img > 1.5, img, 0); I = w.sum()
    xm, ym = (w * xx).sum() / I, (w * yy).sum() / I
    c = np.cov(np.stack([xx.ravel(), yy.ravel()]), aweights=w.ravel() + 1e-12); ev, V = np.linalg.eigh(c); a = V[:, 1]
    return xm, ym, a
for i, n in enumerate(names):
    _, _, sims, cors = store[n]
    s, c = np.clip(sims[0], 0, None), cors[0]
    xm, ym, a = axinfo(s); half = 75 if "L=1" in n or "L=8" in n else 34
    sl = (slice(int(ym) - half, int(ym) + half), slice(int(xm) - half, int(xm) + half))
    vmax = max(s[sl].max(), c[sl].max())
    for j, (im, lab) in enumerate(((s, "SIM toy"), (c, "CORR v4.6"))):
        ax[i, j].imshow(im[sl], origin="lower", cmap="viridis", vmin=0, vmax=vmax); ax[i, j].set_title(f"{n}: {lab}", fontsize=10)
        if half > 34: ax[i, j].add_patch(plt.Rectangle((half - 32, half - 32), 64, 64, fill=False, ec="r", ls="--", lw=1))
    d = (c - s)[sl]; m = np.abs(d).max()
    ax[i, 2].imshow(d, origin="lower", cmap="RdBu_r", vmin=-m, vmax=m); ax[i, 2].set_title("CORR - SIM", fontsize=10)
    # profilo lungo l'asse e trasverso, mediati sulle 24 realizzazioni
    H, W = s.shape; yy, xx = np.mgrid[0:H, 0:W]
    pu_s, pu_c = [], []
    for ss, cc in zip(sims, cors):
        ss = np.clip(ss, 0, None); xm, ym, a = axinfo(ss)
        u = (xx - xm) * a[0] + (yy - ym) * a[1]
        e = np.arange(-1.2 * half, 1.2 * half + 2, 2.0)
        ps = np.histogram(u.ravel(), e, weights=ss.ravel())[0]; pc = np.histogram(u.ravel(), e, weights=cc.ravel())[0]
        if ps[: len(ps) // 2].sum() > ps[len(ps) // 2:].sum(): ps, pc = ps[::-1], pc[::-1]
        pu_s.append(ps); pu_c.append(pc)
    cen = 0.5 * (e[1:] + e[:-1])
    ax[i, 3].plot(cen, np.mean(pu_s, 0), "C0-", label="SIM toy"); ax[i, 3].plot(cen, np.mean(pu_c, 0), "C1-", label="CORR")
    ax[i, 3].set_title("profilo lungo l'asse (media 24 toy)", fontsize=10); ax[i, 3].legend(fontsize=8); ax[i, 3].set_xlabel("px lungo l'asse")
    if half > 34: [ax[i, 3].axvline(v, color="r", ls="--", lw=0.8) for v in (-32, 32)]
plt.suptitle("Correzione v4.6 su toy MC (tela 256x256; riquadro rosso = finestra 64x64 del training)")
plt.tight_layout(); plt.savefig("plot/report/toy_v46_gallery.png", dpi=70)
