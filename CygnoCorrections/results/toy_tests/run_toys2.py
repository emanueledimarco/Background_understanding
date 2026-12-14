"""(a) dipendenza dalla soglia dei momenti per le tracce deboli, (b) profilo di Bragg, (c) contributo di ogni operatore, (d) finestra 64x64."""
import sys, pickle, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "."); sys.path.insert(0, "results/toy_tests")
import toys
from run_toys import CASES, gen, correct, axis_stats, model, SIM_KEY, DATA_KEY, R_POS
store = pickle.load(open("/private/tmp/claude-501/s/435577563897/scratchpad/toy_store.pkl", "rb"))

def wid2(img, axis, thr):
    H, W = img.shape; yy, xx = np.mgrid[0:H, 0:W]; w = np.where(img > thr, img, 0.0); I = w.sum()
    xm, ym = (w * xx).sum() / I, (w * yy).sum() / I
    v = -(xx - xm) * axis[1] + (yy - ym) * axis[0]; return (w * v * v).sum() / I

print("(a) Δσ² larghezza [px²] al variare della soglia dei pesi (media su 24 realizzazioni); 'S' = senza rumore")
for name in ("Fe55 z=25", "MIP L=100", "Bragg L=120", "Bragg L=120 x5"):
    _, _, sims, cors = store[name]; txt = f"   {name:16s}"
    for thr in (1.5, 5.0, 10.0):
        d = [wid2(c, axis_stats(np.clip(s, 0, None))["axis"], thr) - wid2(np.clip(s, 0, None), axis_stats(np.clip(s, 0, None))["axis"], thr) for s, c in zip(sims, cors)]
        txt += f"  soglia {thr:4.1f}: {np.mean(d):+6.1f}"
    print(txt)

print("\n(b) profilo lungo la traccia (Bragg): picco / plateau (primo terzo), posizione del picco")
for name in ("Bragg L=30", "Bragg L=120", "Bragg L=120 x5", "denso L=6 (NR)"):
    _, _, sims, cors = store[name]; pk_s, pk_c, pos_s, pos_c = [], [], [], []
    for s, c in zip(sims, cors):
        a = axis_stats(np.clip(s, 0, None)); b = axis_stats(c, axis=a["axis"])
        L = a["ext"]; edges = np.arange(-0.6 * L, 0.6 * L + 2, 2.0); cen = 0.5 * (edges[1:] + edges[:-1])
        ps = np.histogram(a["u"].ravel(), edges, weights=a["w"].ravel())[0]; pc = np.histogram(b["u"].ravel(), edges, weights=b["w"].ravel())[0]
        ps, pc = ps / ps.sum(), pc / pc.sum()
        # orienta: picco a u > 0
        if cen[np.argmax(ps)] < 0: ps, pc = ps[::-1], pc[::-1]
        third = (cen > -0.5 * L) & (cen < -0.5 * L + L / 3)
        pk_s.append(ps.max() / max(ps[third].mean(), 1e-9)); pk_c.append(pc.max() / max(pc[third].mean(), 1e-9))
        pos_s.append(cen[np.argmax(ps)]); pos_c.append(cen[np.argmax(pc)])
    print(f"   {name:16s} picco/plateau SIM {np.mean(pk_s):5.2f}  CORR {np.mean(pk_c):5.2f}  (rapporto {np.mean(pk_c)/np.mean(pk_s):.3f})   pos picco SIM {np.mean(pos_s):+6.1f} CORR {np.mean(pos_c):+6.1f} px")

print("\n(c) contributo dei singoli operatori (Δσ² larghezza, soglia 5; estensione 2-98%; integrale)")
import copy
def run_variant(imgs, z, **off):
    m = copy.deepcopy(model)
    with torch.no_grad():
        if off.get("halo"): m.raw_halo_a0.fill_(-30.0)
        if off.get("diff"): m.raw_diff0.fill_(0.0); m.mean_net[-1].weight[2].zero_(); m.mean_net[-1].bias[2].fill_(0.0)
        if off.get("zs"): m.raw_sigma_z.fill_(-30.0)
        if off.get("optics"): m.optics_net[-1].weight.zero_(); m.optics_net[-1].bias.zero_()
        if off.get("range"): m.raw_range.fill_(-30.0)
    B = imgs.shape[0]; x = torch.as_tensor(imgs, dtype=torch.float32).unsqueeze(1)
    sc = torch.tensor([[z, *SIM_KEY]] * B); dc = torch.tensor([[z, *DATA_KEY]] * B); pos = torch.tensor([[1152.0 + R_POS, 1152.0]] * B)
    with torch.no_grad(): out = m(F.relu(x), sc, dc, torch.zeros(B, 1), sim_pos=pos)
    return F.relu(out["pred_images"])[:, 0].numpy()
for name in ("Fe55 z=25", "MIP L=100", "Bragg L=120 x5"):
    _, _, sims, _ = store[name]; z = dict(CASES)[name]["z"]
    for lab, off in (("completo", {}), ("senza alone", dict(halo=True)), ("senza diffusione", dict(diff=True)),
                     ("senza spread z", dict(zs=True)), ("senza ottica", dict(optics=True))):
        torch.manual_seed(0); cors = run_variant(sims, z, **off); dw, de, di = [], [], []
        for s, c in zip(sims, cors):
            a = axis_stats(np.clip(s, 0, None)); b = axis_stats(c, axis=a["axis"])
            dw.append(wid2(c, a["axis"], 5.0) - wid2(np.clip(s, 0, None), a["axis"], 5.0)); de.append(b["ext"] - a["ext"]); di.append(b["I"] / a["I"])
        print(f"   {name:16s} {lab:18s} Δσ² {np.mean(dw):+6.1f}  Δestensione {np.mean(de):+6.2f}  I {np.mean(di):.3f}")

print("\n(d) finestra 64x64: correzione sul ritaglio centrale vs correzione sulla tela 256 poi ritagliata")
def crop(a, n=64):
    c = a.shape[-1] // 2; return a[..., c - n // 2:c + n // 2, c - n // 2:c + n // 2]
for name in ("Fe55 z=25", "MIP L=100", "Bragg L=120", "Bragg L=120 x5", "curva L=80"):
    _, _, sims, _ = store[name]; z = dict(CASES)[name]["z"]
    torch.manual_seed(1); full = crop(correct(sims, z)); torch.manual_seed(1); cr = correct(crop(sims), z)
    lost = 1 - np.clip(crop(sims), 0, None).sum((1, 2)) / np.clip(sims, 0, None).sum((1, 2))
    dI = cr.sum((1, 2)) / full.sum((1, 2)) - 1
    dpix = np.abs(cr - full).sum((1, 2)) / full.sum((1, 2))
    # bordo: luce nelle 4 colonne/righe esterne del ritaglio
    edge = np.ones((64, 64), bool); edge[4:-4, 4:-4] = False
    de = cr[:, edge].sum(1) / full[:, edge].sum(1).clip(1e-6) - 1
    print(f"   {name:16s} luce fuori dai 64x64 {100*lost.mean():5.1f}%  | ritaglio vs tela: integrale {100*dI.mean():+5.1f}%  diff. pixel per pixel {100*dpix.mean():5.1f}%  luce al bordo {100*de.mean():+6.1f}%")
