"""Tracce deboli: da dove viene il restringimento? Modello con tutto spento, poi un operatore alla volta."""
import sys, copy, pickle, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "."); sys.path.insert(0, "results/toy_tests")
from run_toys import CASES, axis_stats, model, SIM_KEY, DATA_KEY, R_POS
store = pickle.load(open("/private/tmp/claude-501/s/435577563897/scratchpad/toy_store.pkl", "rb"))
def wid2(img, axis, thr=5.0):
    H, W = img.shape; yy, xx = np.mgrid[0:H, 0:W]; w = np.where(img > thr, img, 0.0); I = w.sum()
    xm, ym = (w * xx).sum() / I, (w * yy).sum() / I; v = -(xx - xm) * axis[1] + (yy - ym) * axis[0]; return (w * v * v).sum() / I
def variant(keep):
    m = copy.deepcopy(model)
    with torch.no_grad():
        if "halo" not in keep: m.raw_halo_a0.fill_(-30.0)
        if "diff" not in keep: m.raw_diff0.fill_(0.0); m.mean_net[-1].weight[2].zero_(); m.mean_net[-1].bias[2].fill_(0.0)
        if "zs" not in keep: m.raw_sigma_z.fill_(-30.0)
        if "optics" not in keep: m.optics_net[-1].weight.zero_(); m.optics_net[-1].bias.zero_()
        if "range" not in keep: m.raw_range.fill_(-30.0)   # resta il fattore di densita' 1.12
        if "gain" not in keep: m.mean_net[-1].weight[0].zero_(); m.mean_net[-1].bias[0].fill_(0.0); m.std_net[-1].weight[0].zero_(); m.std_net[-1].bias[0].fill_(-30.0)
        if "sat" not in keep: m.mean_net[-1].weight[1].zero_(); m.mean_net[-1].bias[1].fill_(0.0); m.std_net[-1].weight[1].zero_(); m.std_net[-1].bias[1].fill_(-30.0)
        if "noise" not in keep: m.raw_noise_scale.fill_(0.0)
    return m
def run(m, sims, z):
    B = sims.shape[0]; x = torch.as_tensor(sims, dtype=torch.float32).unsqueeze(1)
    sc = torch.tensor([[z, *SIM_KEY]] * B); dc = torch.tensor([[z, *DATA_KEY]] * B); pos = torch.tensor([[1152.0 + R_POS, 1152.0]] * B)
    with torch.no_grad(): return F.relu(m(F.relu(x), sc, dc, torch.zeros(B, 1), sim_pos=pos)["pred_images"])[:, 0].numpy()
ALL = {"halo", "diff", "zs", "optics", "range", "gain", "sat", "noise"}
for name in ("Fe55 z=25", "MIP L=100", "Bragg L=120 x5"):
    _, _, sims, _ = store[name]; z = dict(CASES)[name]["z"]
    for lab, keep in (("identita' (tutto spento)", set()), ("+ solo guadagno", {"gain"}), ("+ solo saturazione", {"sat"}),
                      ("+ solo rumore x1.34", {"noise"}), ("+ solo range", {"range"}), ("tutto", ALL)):
        torch.manual_seed(0); cors = run(variant(keep), sims, z); dw, de, di = [], [], []
        for s, c in zip(sims, cors):
            s0 = np.clip(s, 0, None); a = axis_stats(s0); b = axis_stats(c, axis=a["axis"])
            dw.append(wid2(c, a["axis"]) - wid2(s0, a["axis"])); de.append(b["ext"] - a["ext"]); di.append(b["I"] / a["I"])
        print(f"{name:16s} {lab:26s} Δσ² {np.mean(dw):+6.1f}  Δestensione {np.mean(de):+6.2f}  I {np.mean(di):.3f}", flush=True)

print("\nVerifica: alone e Delta_0 spenti insieme (resta k*z, spread z, ottica, range, saturazione, guadagno)")
for name in ("Fe55 z=25", "MIP L=100", "MIP L=200", "Bragg L=120", "Bragg L=120 x5", "denso L=6 (NR)"):
    _, _, sims, _ = store[name]; z = dict(CASES)[name]["z"]
    for lab, keep, d0zero in (("tutto", ALL, False), ("senza alone", ALL - {"halo"}, False), ("senza alone e Δ0", ALL - {"halo"}, True)):
        m = variant(keep)
        if d0zero:
            with torch.no_grad(): m.raw_diff0.fill_(0.0)
        torch.manual_seed(0); cors = run(m, sims, z); dw, de, di = [], [], []
        for s, c in zip(sims, cors):
            s0 = np.clip(s, 0, None); a = axis_stats(s0); b = axis_stats(c, axis=a["axis"])
            dw.append(wid2(c, a["axis"]) - wid2(s0, a["axis"])); de.append(b["ext"] - a["ext"]); di.append(b["I"] / a["I"])
        print(f"{name:16s} {lab:20s} Δσ² {np.mean(dw):+6.1f}  Δestensione {np.mean(de):+6.2f}  I {np.mean(di):.3f}", flush=True)

print("\nOperatori geometrici da soli (partendo dall'identita')")
for name in ("Fe55 z=25", "MIP L=100", "Bragg L=120 x5"):
    _, _, sims, _ = store[name]; z = dict(CASES)[name]["z"]
    for lab, keep in (("+ solo diffusione (Δ0+kz)", {"diff"}), ("+ diffusione + spread z", {"diff", "zs"}),
                      ("+ solo ottica", {"optics"}), ("+ solo alone", {"halo"}), ("+ guadagno+sat", {"gain", "sat"}),
                      ("+ guadagno+sat+ottica", {"gain", "sat", "optics"})):
        torch.manual_seed(0); cors = run(variant(keep), sims, z); dw, de, di = [], [], []
        for s, c in zip(sims, cors):
            s0 = np.clip(s, 0, None); a = axis_stats(s0); b = axis_stats(c, axis=a["axis"])
            dw.append(wid2(c, a["axis"]) - wid2(s0, a["axis"])); de.append(b["ext"] - a["ext"]); di.append(b["I"] / a["I"])
        print(f"{name:16s} {lab:28s} Δσ² {np.mean(dw):+6.1f}  Δestensione {np.mean(de):+6.2f}  I {np.mean(di):.3f}", flush=True)
print("ottica a r=300 (z=25):", model.optics_deltas(torch.tensor([[1452.0, 1152.0]]), torch.tensor([25.0])).tolist())
