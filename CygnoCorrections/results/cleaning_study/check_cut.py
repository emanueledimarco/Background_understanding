import pickle, sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "."); sys.path.insert(0, "results/cleaning_study")
from data_reading.cluster import swap_cluster_xy
from data_reading.cluster import secondary_deposit_fraction as secondary_fraction
KW = dict(thr_abs=4.0, thr_rel=0.08, sigma=2.0)
b = pickle.load(open("results/cleaning_study/real_sample.pkl", "rb"))
for cl in b["sim"].values():
    for c in cl: swap_cluster_xy(c)
edges = np.array([0, 4, 8, 12, 18, 26, 40])
def prof(cl):
    s = np.zeros(len(edges) - 1)
    for c in cl:
        w = np.clip(c.pix[:, 2], 0, None); i = np.argmax(w)
        r = np.hypot(c.pix[:, 0] - c.pix[i, 0], c.pix[:, 1] - c.pix[i, 1])
        h, _ = np.histogram(r, edges, weights=w); s += h / w.sum()
    return s / len(cl)
print("frazione di luce per anello di distanza dal pixel di massimo", edges)
ex = []
for z in (5.0, 25.0, 46.5):
    for lab, d in (("SIM", b["sim"]), ("DATA", b["data"])):
        k = [k for k in d if k[0] == z][0]; cl = d[k]
        f = np.array([secondary_fraction(c, **KW)[0] for c in cl]); keep = f <= 0.05
        print(f"z={z:4} {lab:4} prima ", np.round(prof(cl), 3), f" dopo ", np.round(prof([c for c, k_ in zip(cl, keep) if k_]), 3), f" scartati {100*(1-keep.mean()):.1f}%")
        if lab == "DATA": ex += [(z, c, fi) for c, fi in zip(cl, f) if fi > 0.05][:4]
fig, ax = plt.subplots(3, 4, figsize=(12, 9))
for a, (z, c, fi) in zip(ax.ravel(), ex):
    a.imshow(np.clip(c.to_image(64), 0, None), origin="lower", cmap="viridis"); a.set_title(f"DATA z={z}  f_sec={fi:.2f}", fontsize=9); a.axis("off")
plt.tight_layout(); plt.savefig("plot/report/multideposit_examples.png", dpi=90)
