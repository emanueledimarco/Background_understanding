import torch
import torch.nn.functional as F
from training.clusterTraining import (
    build_dataloader,
    build_model_from_dataset,
    compute_physical_scalars_from_image,
    wasserstein_1d_loss,
)

pkl = "data/cache/cygno_clusters_dataset.pkl"
ckpt = "/Users/emanuele/Work/cygno/cygno04/Background_understanding/CygnoCorrections/results/configuration_limerun4_v2/saved_states/best_model.pt"
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

dataset, loader = build_dataloader(pkl, batch_size=32, n_clusters=32, shuffle=False, num_workers=0)
model = build_model_from_dataset(dataset, device=device, loader=loader)
state = torch.load(ckpt, map_location=device, weights_only=False)
model.load_state_dict(state["model_state_dict"])
model.eval()
print(f"Loaded epoch: {state.get('epoch', '?')}")

batch = next(iter(loader))
sim_img = F.relu(batch["sim_images"]).to(device)
data_img = F.relu(batch["data_images"]).to(device)
sim_cond = batch["sim_cond"].to(device)
data_cond = batch["data_cond"].to(device)
sim_scal = batch["sim_scalars"].to(device)

B, N, H, W = sim_img.shape
s_img = sim_img.reshape(B * N, 1, H, W)
d_img = data_img.reshape(B * N, 1, H, W)
s_cond = sim_cond.reshape(B * N, -1) if sim_cond.ndim == 3 else sim_cond.repeat_interleave(N, dim=0)
d_cond = data_cond.reshape(B * N, -1) if data_cond.ndim == 3 else data_cond.repeat_interleave(N, dim=0)
s_scal = sim_scal.reshape(B * N, -1)

with torch.no_grad():
    out = model(s_img, s_cond, d_cond, s_scal, compute_identity=False)
    p_img = F.relu(out["pred_images"])

# 1. Statistiche PSF e gain
k = out["psf_kernel"]
K = k.shape[-1]
c = K // 2
ax = torch.arange(K, device=k.device, dtype=k.dtype) - c
gy, gx = torch.meshgrid(ax, ax, indexing="ij")
var_x = (k * gx**2).sum(dim=(-1, -2))
var_y = (k * gy**2).sum(dim=(-1, -2))
cov_xy = (k * gx * gy).sum(dim=(-1, -2))
tr = var_x + var_y
det = (var_x * var_y - cov_xy**2).clamp(min=0.0)
disc = torch.sqrt((0.25 * tr**2 - det).clamp(min=0.0))
sig_maj = torch.sqrt((0.5 * tr + disc).clamp(min=1e-8))
sig_min = torch.sqrt((0.5 * tr - disc).clamp(min=1e-8))
g = out["gain"]
print(
    f"PSF K={K} | center_mass med={k[:,0,c,c].median().item():.4f} "
    f"| sig_maj q50/q90/max={sig_maj.median().item():.3f}/{sig_maj.quantile(0.9).item():.3f}/{sig_maj.max().item():.3f} "
    f"| sig_min q50/max={sig_min.median().item():.3f}/{sig_min.max().item():.3f}"
)
print(f"gain min/med/max: {g.min().item():.4f} / {g.median().item():.4f} / {g.max().item():.4f}")

# 2. Quantili osservabili fisiche (SIM vs PRED vs DATA)
s_ph = compute_physical_scalars_from_image(s_img).view(B, N, 8)
p_ph = compute_physical_scalars_from_image(p_img).view(B, N, 8)
d_ph = compute_physical_scalars_from_image(d_img).view(B, N, 8)

names = [(0, "logInt"), (1, "Length"), (2, "Width"), (6, "Ecc"), (7, "relPeak")]
qs = torch.tensor([0.25, 0.50, 0.75], device=device)
for idx, name in names:
    sq = torch.quantile(s_ph[..., idx].reshape(-1), qs).cpu().numpy().round(4)
    pq = torch.quantile(p_ph[..., idx].reshape(-1), qs).cpu().numpy().round(4)
    dq = torch.quantile(d_ph[..., idx].reshape(-1), qs).cpu().numpy().round(4)
    print(f"{name:7s} | SIM={sq} | PRED={pq} | DATA={dq}")

# 3. Scomposizione esatta di geometry_1d (pesata x150) e confronto con rumore 16vs16 di DATA
L_len = wasserstein_1d_loss(p_ph[..., 1], d_ph[..., 1], "l1").item()
L_wid = wasserstein_1d_loss(p_ph[..., 2], d_ph[..., 2], "l1").item()
L_ecc = wasserstein_1d_loss(p_ph[..., 6], d_ph[..., 6], "l1").item()
L_pk  = wasserstein_1d_loss(p_ph[..., 7], d_ph[..., 7], "l1").item()
print(
    f"geometry_1d breakdown (x150): len={150*L_len:.1f} | wid={150*L_wid:.1f} "
    f"| 2*ecc={150*2*L_ecc:.1f} | 25*relPeak={150*25*L_pk:.1f} "
    f"| sum={150*(L_len+L_wid+2*L_ecc+25*L_pk):.1f}"
)

# Stima pavimento campionario DATA-vs-DATA (split 16 vs 16, scalato /sqrt(2) per N=32)
f_len = wasserstein_1d_loss(d_ph[:, :16, 1], d_ph[:, 16:, 1], "l1").item() / 1.414
f_wid = wasserstein_1d_loss(d_ph[:, :16, 2], d_ph[:, 16:, 2], "l1").item() / 1.414
f_ecc = wasserstein_1d_loss(d_ph[:, :16, 6], d_ph[:, 16:, 6], "l1").item() / 1.414
f_pk  = wasserstein_1d_loss(d_ph[:, :16, 7], d_ph[:, 16:, 7], "l1").item() / 1.414
print(
    f"DATA-vs-DATA noise floor (~N=32, x150): len={150*f_len:.1f} | wid={150*f_wid:.1f} "
    f"| 2*ecc={150*2*f_ecc:.1f} | 25*relPeak={150*25*f_pk:.1f} "
    f"| sum={150*(f_len+f_wid+2*f_ecc+25*f_pk):.1f}"
)