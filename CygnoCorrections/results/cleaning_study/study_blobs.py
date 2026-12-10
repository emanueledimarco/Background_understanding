"""Luce fuori dal deposito principale: SIM vs DATI, per scegliere il taglio."""
import pickle, sys, numpy as np
from scipy import ndimage
sys.path.insert(0, ".")
from data_reading.cluster import swap_cluster_xy

def secondary_fraction(c, size=96, sigma=1.5, thr_abs=1.5, thr_rel=0.04):
    img = np.zeros((size, size), np.float32)
    x = np.round(c.pix[:, 0]).astype(int) + size // 2
    y = np.round(c.pix[:, 1]).astype(int) + size // 2
    ok = (x >= 0) & (x < size) & (y >= 0) & (y < size)
    img[y[ok], x[ok]] += np.clip(c.pix[ok, 2], 0, None)
    tot = img.sum()
    if tot <= 0:
        return 0.0, 1
    sm = ndimage.gaussian_filter(img, sigma)
    mask = sm > max(thr_abs, thr_rel * sm.max())
    lab, n = ndimage.label(mask, structure=np.ones((3, 3)))
    if n == 0:
        return 1.0, 0
    light = ndimage.sum(img, lab, index=np.arange(1, n + 1))
    main = int(np.argmax(light)) + 1
    other = light.sum() - light[main - 1]
    return float(other / tot), n

b = pickle.load(open(sys.argv[1], "rb"))
for cl in b["sim"].values():
    for c in cl: swap_cluster_xy(c)
kw = dict(a.split("=") for a in sys.argv[2:]); kw = {k: float(v) for k, v in kw.items()}
print("parametri", kw)
print("%-34s %6s %6s %6s %6s | %s" % ("", "f>2%", "f>5%", "f>10%", "f>20%", "quota luce secondaria nei f>5% | f>5% fra lunghi (L>p90 SIM)"))
for z in sorted({k[0] for k in b["sim"]}):
    sk = [k for k in b["sim"] if k[0] == z][0]
    L90 = np.percentile([c.length for c in b["sim"][sk]], 90)
    for lab, cl in [("SIM", b["sim"][sk])] + [("DATA " + str(k[1:]), b["data"][k]) for k in b["data"] if k[0] == z]:
        f = np.array([secondary_fraction(c, **kw)[0] for c in cl])
        integ = np.array([np.clip(c.pix[:, 2], 0, None).sum() for c in cl])
        L = np.array([c.length for c in cl]); lng = L > L90
        sec = f * integ
        print("%-34s %6.3f %6.3f %6.3f %6.3f | %.2f | %.3f (n=%d)" % (
            f"z={z} {lab}", (f > .02).mean(), (f > .05).mean(), (f > .10).mean(), (f > .20).mean(),
            sec[f > .05].sum() / max(sec.sum(), 1e-9), (f[lng] > .05).mean() if lng.any() else np.nan, lng.sum()))
