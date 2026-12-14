"""Parametri della correzione in funzione delle condizioni dei dati (P, H, z); banda = intervallo del training."""
import torch, sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, ".")
from training.apply_correction import load_transport_model
m = load_transport_model(sys.argv[1] if len(sys.argv) > 1 else "results/v46_run1/best_model.pt")
out = sys.argv[2] if len(sys.argv) > 2 else "plot/report/correction_vs_conditions.png"
def params(z, P, T, H):
    z, P, T, H = map(float, (z, P, T, H))
    with torch.no_grad():
        s = m.condition_summary((z, 0.0214, 1450.0), (z, P, T, H))
    tok = dict(t.split("=", 1) for t in s.split() if "=" in t)
    return float(tok["gain"]), float(tok["δ"]), float(s.split("(")[1].split("px²")[0])
fig, ax = plt.subplots(2, 3, figsize=(16, 8.5))
scan = {"P [bar]": (np.linspace(0.87, 0.95, 33), (0.894, 0.924), lambda z, v: (z, v, 21.4, 1.3)),
        "H": (np.linspace(0.3, 4.0, 38), (0.9, 1.7), lambda z, v: (z, 0.916, 21.4, v))}
for row, (lab, (vals, rng_, f)) in enumerate(scan.items()):
    for z, col in ((5.0, "C0"), (25.0, "C1"), (46.5, "C2")):
        r = np.array([params(*f(z, v)) for v in vals])
        for j in range(3):
            ax[row, j].plot(vals, r[:, j], color=col, label=f"z = {z:g} cm")
    for j, yl in enumerate(("guadagno dati/SIM", "δ saturazione", "Δ_diff [px²]")):
        ax[row, j].axvspan(*rng_, color="0.85", zorder=0, label="intervallo del training" if j == 0 else None)
        ax[row, j].set_xlabel(lab); ax[row, j].set_ylabel(yl)
    ax[row, 0].legend(fontsize=9)
plt.suptitle("Parametri della correzione v4.6 vs condizioni dei dati (T = 21.4 °C; T nel training: 21.1–21.4 °C)")
plt.tight_layout(); plt.savefig(out, dpi=80); print(out)
