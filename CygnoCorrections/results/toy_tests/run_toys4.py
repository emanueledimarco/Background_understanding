"""Ipotesi: il fondo di rumore rettificato (relu) entra nel segnale S e gli operatori lo spostano."""
import sys, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "."); sys.path.insert(0, "results/toy_tests")
import toys
from run_toys import axis_stats, model, SIM_KEY, DATA_KEY, R_POS
from run_toys3 import variant, wid2
rng = np.random.default_rng(3)
z = 25.0
sc = torch.tensor([[z, *SIM_KEY]]); dc = torch.tensor([[z, *DATA_KEY]])
with torch.no_grad():
    h = model.cond_encoder(sc, dc); mu = model.mean_net(torch.cat(h, -1))
    print(f"Δ_diff per (P,T,H)={DATA_KEY} a z=25: {model.diffusion_delta(mu, torch.tensor([z])).item():+.2f} px²")
def batch(kind, n=24, noise=True, **kw):
    out = []
    for _ in range(n):
        pts, w = (np.zeros((1, 2)), np.ones(1)) if kind == "spot" else toys.track_points(**kw)
        obs, S = toys.render(pts, w * kw.pop("L", 1.0) if False else w * LIGHT, toys.SIG0_2 + toys.D2 * z, 256, rng=rng, noise=noise)
        out.append(obs)
    return np.stack(out)
def run_m(m, sims):
    B = sims.shape[0]; x = torch.as_tensor(sims, dtype=torch.float32).unsqueeze(1)
    with torch.no_grad():
        return F.relu(m(F.relu(x), sc.repeat(B, 1), dc.repeat(B, 1), torch.zeros(B, 1), sim_pos=torch.tensor([[1152.0 + R_POS, 1152.0]] * B))["pred_images"])[:, 0].numpy()
def measure(sims, cors):
    dw, di = [], []
    for s, c in zip(sims, cors):
        s0 = np.clip(s, 0, None); a = axis_stats(s0); dw.append(wid2(c, a["axis"], 0.5) - wid2(s0, a["axis"], 0.5)); di.append(c.sum() / s0.sum())
    return np.mean(dw), np.mean(di)
for lab, kind, LIGHT, kw in (("Fe55", "spot", 11000.0, {}), ("MIP 60/px", "track", 6000.0, dict(length=100, dedx="flat", angle=0.4)),
                             ("traccia 300/px", "track", 30000.0, dict(length=100, dedx="flat", angle=0.4))):
    for noise in (False, True):
        sims = batch(kind, noise=noise, **kw)
        for dlab, d0 in (("Δ appreso", None), ("Δ forzato +6 px²", 6.0)):
            m = variant({"diff"})
            if d0 is not None:
                with torch.no_grad():
                    m.mean_net[-1].weight[2].zero_(); m.mean_net[-1].bias[2].fill_(0.0); m.raw_diff0.fill_(float(np.arctanh(d0 / m.diff0_max)))
            torch.manual_seed(0); dw, di = measure(sims, run_m(m, sims))
            print(f"{lab:15s} {'con rumore ' if noise else 'senza rumore'}  {dlab:17s} Δσ² {dw:+6.1f}  I {di:.3f}")
