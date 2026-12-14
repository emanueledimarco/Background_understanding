from collections import defaultdict
import math
import os
import pickle
from contextlib import contextmanager

import matplotlib

matplotlib.use("Agg")
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data_reading.clusterDataset import ConditionalClusterDataset
from data_reading.read_data_2D import make_cygno_collate_fn


# =====================================================================
# 1. DEVICE & DATALOADER UTILITIES
# =====================================================================

def _resolve_device(device=None):
    if device is None or str(device).lower() in ("none", "auto", ""):
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(device)


def build_dataloader(
    inputfile,
    batch_size=32,
    n_clusters=32,
    shuffle=True,
    is_test=False,
    num_workers=0,
    **dataset_kwargs,
):
    # dataset_kwargs: split, val_fraction, split_seed, max_test_items,
    # min_clusters_per_condition (vedi ConditionalClusterDataset)
    dataset = ConditionalClusterDataset(
        pkl_file=inputfile, n_clusters=n_clusters, is_test=is_test, **dataset_kwargs
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=False,
        collate_fn=make_cygno_collate_fn(dataset),
    )
    return dataset, loader


def _compute_condition_stats(dataset, loader=None):
    if isinstance(dataset, str):
        if loader is not None and hasattr(loader, "dataset"):
            dataset = loader.dataset
        else:
            with open(dataset, "rb") as f:
                payload = pickle.load(f)
            sim_keys = np.asarray(list(payload["sim"].keys()), dtype=np.float32)
            data_keys = np.asarray(list(payload["data"].keys()), dtype=np.float32)
            return (
                sim_keys.mean(axis=0),
                np.maximum(sim_keys.std(axis=0), 1e-6),
                data_keys.mean(axis=0),
                np.maximum(data_keys.std(axis=0), 1e-6),
            )

    if hasattr(dataset, "sim_dict"):
        sim_keys = np.asarray(list(dataset.sim_dict.keys()), dtype=np.float32)
    else:
        sim_keys = np.asarray(
            [k for keys in dataset.sim_keys_by_z.values() for k in keys],
            dtype=np.float32,
        )

    if hasattr(dataset, "data_dict"):
        data_keys = np.asarray(list(dataset.data_dict.keys()), dtype=np.float32)
    else:
        data_keys = np.asarray(
            [k for keys in dataset.data_keys_by_z.values() for k in keys],
            dtype=np.float32,
        )

    sim_mean = sim_keys.mean(axis=0)
    sim_std = np.maximum(sim_keys.std(axis=0), 1e-6)
    data_mean = data_keys.mean(axis=0)
    data_std = np.maximum(data_keys.std(axis=0), 1e-6)
    return sim_mean, sim_std, data_mean, data_std


def _resolve_dataset_and_loader(
    dataset,
    loader,
    device=None,
    file_arg=None,
    batch_size=32,
    n_clusters=32,
    is_test=False,
):
    if isinstance(dataset, str):
        inputfile = dataset
        if isinstance(loader, str):
            if loader.startswith(("cpu", "mps", "cuda")):
                device = loader
            else:
                file_arg = loader
        dataset, loader = build_dataloader(
            inputfile,
            batch_size=batch_size,
            n_clusters=n_clusters,
            shuffle=not is_test,
            is_test=is_test,
            num_workers=0,
        )
    elif loader is None:
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=not is_test,
            num_workers=0,
            pin_memory=False,
            collate_fn=make_cygno_collate_fn(dataset),
        )
    device = _resolve_device(device)
    return dataset, loader, device, file_arg


def _extract_state_dict(checkpoint_obj):
    if isinstance(checkpoint_obj, dict) and "model_state_dict" in checkpoint_obj:
        ep = checkpoint_obj.get("epoch", "?")
        print(f"===> Rilevato checkpoint completo. Estraggo 'model_state_dict' (epoca {ep}).")
        return checkpoint_obj["model_state_dict"]
    return checkpoint_obj


# =====================================================================
# 2. PHYSICAL SCALARS, PROFILES & LOSS METRICS (MPS-SAFE)
# =====================================================================

_GRID_CACHE = {}
_DIAG_PROJ_CACHE = {}


def _get_coord_grid(H, W, device, dtype):
    key = (H, W, str(device), str(dtype))
    if key not in _GRID_CACHE:
        gy, gx = torch.meshgrid(
            torch.arange(H, device=device, dtype=dtype),
            torch.arange(W, device=device, dtype=dtype),
            indexing="ij",
        )
        _GRID_CACHE[key] = (gx.view(1, 1, H, W), gy.view(1, 1, H, W))
    return _GRID_CACHE[key]


def _get_diag_projections(H, W, device, dtype, num_bins=64):
    key = (H, W, num_bins, str(device), str(dtype))
    if key not in _DIAG_PROJ_CACHE:
        gy, gx = torch.meshgrid(
            torch.arange(H, dtype=torch.float32),
            torch.arange(W, dtype=torch.float32),
            indexing="ij",
        )
        # Diagonale +45 deg: x + y in [0, H + W - 2]
        d1 = ((gx + gy) * (num_bins - 1) / max(H + W - 2, 1)).round().long()
        # Diagonale -45 deg: x - y + H - 1 in [0, H + W - 2]
        d2 = (
            ((gx - gy + (H - 1)) * (num_bins - 1) / max(H + W - 2, 1))
            .round()
            .long()
        )
        P1 = torch.zeros((H * W, num_bins), dtype=torch.float32)
        P2 = torch.zeros((H * W, num_bins), dtype=torch.float32)
        idx = torch.arange(H * W)
        P1[idx, d1.reshape(-1)] = 1.0
        P2[idx, d2.reshape(-1)] = 1.0
        _DIAG_PROJ_CACHE[key] = (
            P1.to(device=device, dtype=dtype),
            P2.to(device=device, dtype=dtype),
        )
    return _DIAG_PROJ_CACHE[key]


def compute_centroids(imgs, noise_threshold=1.5):
    if imgs.ndim == 3:
        imgs = imgs.unsqueeze(1)
    _, _, H, W = imgs.shape
    gx, gy = _get_coord_grid(H, W, imgs.device, imgs.dtype)

    imgs_pos = F.relu(imgs)
    soft_mask = torch.sigmoid((imgs_pos - noise_threshold) * 5.0)
    core = imgs_pos * soft_mask
    norm = core.sum(dim=(-1, -2), keepdim=True) + 1e-8
    w = core / norm

    x_mean = (w * gx).sum(dim=(-1, -2)).squeeze(-1)
    y_mean = (w * gy).sum(dim=(-1, -2)).squeeze(-1)
    return torch.stack([x_mean, y_mean], dim=-1)


def compute_physical_scalars_from_image(imgs, noise_threshold=1.5):
    """
    Restituisce 8 osservabili fisiche differenziabili [M, 8]:
      0: log10(integral + 1)
      1: length (2 * sqrt(lambda_max))
      2: width  (2 * sqrt(lambda_min))
      3: log10(area + 1)
      4: x_mean
      5: y_mean
      6: eccentricity (sqrt(1 - lambda_min / lambda_max))
      7: rel_peak (Top4 / integral)
    """
    if imgs.ndim == 3:
        imgs = imgs.unsqueeze(1)
    _, _, H, W = imgs.shape
    gx, gy = _get_coord_grid(H, W, imgs.device, imgs.dtype)

    imgs_pos = F.relu(imgs)
    soft_mask = torch.sigmoid((imgs_pos - noise_threshold) * 5.0)
    core = imgs_pos * soft_mask

    integral = core.sum(dim=(-1, -2)).squeeze(-1)
    log_integral = torch.log10(integral + 1.0)

    area = soft_mask.sum(dim=(-1, -2)).squeeze(-1)
    log_area = torch.log10(area + 1.0)

    w = core / (core.sum(dim=(-1, -2), keepdim=True) + 1e-8)
    x_mean = (w * gx).sum(dim=(-1, -2)).squeeze(-1)
    y_mean = (w * gy).sum(dim=(-1, -2)).squeeze(-1)

    dx = gx - x_mean.view(-1, 1, 1, 1)
    dy = gy - y_mean.view(-1, 1, 1, 1)

    cxx = (w * dx * dx).sum(dim=(-1, -2)).squeeze(-1)
    cyy = (w * dy * dy).sum(dim=(-1, -2)).squeeze(-1)
    cxy = (w * dx * dy).sum(dim=(-1, -2)).squeeze(-1)

    tr = cxx + cyy
    diff = cxx - cyy
    disc = torch.sqrt(diff * diff + 4.0 * cxy * cxy + 1e-8)

    lmax = (0.5 * (tr + disc)).clamp(min=1e-6)
    lmin = (0.5 * (tr - disc)).clamp(min=1e-6)

    length = 2.0 * torch.sqrt(lmax)
    width = 2.0 * torch.sqrt(lmin)
    eccentricity = torch.sqrt((1.0 - lmin / (lmax + 1e-6)).clamp(min=1e-6))

    k_top = min(4, H * W)
    top4 = torch.topk(core.flatten(1), k=k_top, dim=1).values.sum(dim=1)
    rel_peak = top4 / (integral + 1e-8)

    return torch.stack(
        [
            log_integral,
            length,
            width,
            log_area,
            x_mean,
            y_mean,
            eccentricity,
            rel_peak,
        ],
        dim=-1,
    )


def extract_profiles_with_diagonals(imgs_norm):
    """
    Proiezioni 1D lungo X, Y e le due diagonali a +-45 deg (senza torch.diagonal per MPS).
    Input: [M, 1, H, W] -> Output: [M, W + H + 128]
    """
    M, _, H, W = imgs_norm.shape
    prof_x = imgs_norm.sum(dim=-2).squeeze(1)
    prof_y = imgs_norm.sum(dim=-1).squeeze(1)

    P1, P2 = _get_diag_projections(H, W, imgs_norm.device, imgs_norm.dtype, num_bins=64)
    flat = imgs_norm.reshape(M, H * W)
    prof_d1 = flat @ P1
    prof_d2 = flat @ P2

    return torch.cat([prof_x, prof_y, prof_d1, prof_d2], dim=-1)


def compute_radial_profile(imgs, num_bins=16, r_max=28.0):
    """
    Profilo radiale normalizzato rispetto al centroide del cluster [M, num_bins].
    """
    if imgs.ndim == 3:
        imgs = imgs.unsqueeze(1)
    M, _, H, W = imgs.shape
    gx, gy = _get_coord_grid(H, W, imgs.device, imgs.dtype)

    imgs_pos = F.relu(imgs)
    norm = imgs_pos.sum(dim=(-1, -2), keepdim=True) + 1e-8
    w = imgs_pos / norm

    xm = (w * gx).sum(dim=(-1, -2), keepdim=True)
    ym = (w * gy).sum(dim=(-1, -2), keepdim=True)
    r = torch.sqrt((gx - xm) ** 2 + (gy - ym) ** 2 + 1e-6).reshape(M, H * W, 1)

    centers = torch.linspace(
        0.0, r_max, num_bins, device=imgs.device, dtype=imgs.dtype
    ).view(1, 1, num_bins)
    bin_w = r_max / max(num_bins - 1, 1)
    weights = torch.exp(-0.5 * ((r - centers) / (0.75 * bin_w)) ** 2)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-8)

    w_flat = w.reshape(M, 1, H * W)
    radial = torch.bmm(w_flat, weights).squeeze(1)
    return radial


def compute_mmd_loss(x, y, sigmas=(0.01, 0.05, 0.1, 0.5)):
    """
    MMD multi-scala via matmul (supporta [N, D] e [B, N, D], sicuro su MPS).
    """
    x_sq = (x * x).sum(dim=-1, keepdim=True)
    y_sq = (y * y).sum(dim=-1, keepdim=True)

    dist_xx = (
        x_sq + x_sq.transpose(-1, -2) - 2.0 * torch.matmul(x, x.transpose(-1, -2))
    ).clamp(min=0.0)
    dist_yy = (
        y_sq + y_sq.transpose(-1, -2) - 2.0 * torch.matmul(y, y.transpose(-1, -2))
    ).clamp(min=0.0)
    dist_xy = (
        x_sq + y_sq.transpose(-1, -2) - 2.0 * torch.matmul(x, y.transpose(-1, -2))
    ).clamp(min=0.0)

    mmd = 0.0
    for s in sigmas:
        gamma = 1.0 / (2.0 * (s * s))
        k_xx = torch.exp(-gamma * dist_xx).mean(dim=(-2, -1))
        k_yy = torch.exp(-gamma * dist_yy).mean(dim=(-2, -1))
        k_xy = torch.exp(-gamma * dist_xy).mean(dim=(-2, -1))
        mmd = mmd + (k_xx + k_yy - 2.0 * k_xy).mean()
    return mmd / len(sigmas)


def wasserstein_1d_loss(pred_vec, target_vec, mode="l1"):
    """
    Distanza Wasserstein 1D lungo l'ultima dimensione (indici ordinati su CPU per evitare hang MPS).
    """
    p_idx = torch.argsort(pred_vec.detach().cpu(), dim=-1).to(pred_vec.device)
    t_idx = torch.argsort(target_vec.detach().cpu(), dim=-1).to(target_vec.device)
    p_s = torch.gather(pred_vec, -1, p_idx)
    t_s = torch.gather(target_vec, -1, t_idx)
    loss_fn = F.mse_loss if mode == "mse" else F.l1_loss
    return loss_fn(p_s, t_s)


# =====================================================================
# 3. CONDITION ENCODER & LOCAL DETECTOR TRANSPORT MODEL (v3.2)
# =====================================================================

class ConditionEncoder(nn.Module):
    """
    Codifica separatamente:
      - z (coordinata di drift condivisa) -> h_z
      - parametri SIM (alpha, lambda)     -> h_sim
      - parametri DATA (P, T, H)          -> h_data
    con standardizzazione salvata nei buffer del checkpoint.
    """

    def __init__(self, sim_dim=3, data_dim=4, emb_dim=64):
        super().__init__()
        self.sim_dim = sim_dim
        self.data_dim = data_dim
        self.emb_dim = emb_dim

        self.register_buffer("sim_mean", torch.zeros(1, sim_dim))
        self.register_buffer("sim_std", torch.ones(1, sim_dim))
        self.register_buffer("data_mean", torch.zeros(1, data_dim))
        self.register_buffer("data_std", torch.ones(1, data_dim))

        self.z_net = nn.Sequential(
            nn.Linear(1, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
            nn.SiLU(),
        )
        self.sim_net = nn.Sequential(
            nn.Linear(max(sim_dim - 1, 1), emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
            nn.SiLU(),
        )
        self.data_net = nn.Sequential(
            nn.Linear(max(data_dim - 1, 1), emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
            nn.SiLU(),
        )

    def set_normalization(self, sim_mean, sim_std, data_mean, data_std):
        device = self.sim_mean.device
        dtype = self.sim_mean.dtype
        self.sim_mean.copy_(
            torch.as_tensor(sim_mean, device=device, dtype=dtype).view(1, -1)
        )
        self.sim_std.copy_(
            torch.as_tensor(sim_std, device=device, dtype=dtype)
            .clamp(min=1e-6)
            .view(1, -1)
        )
        self.data_mean.copy_(
            torch.as_tensor(data_mean, device=device, dtype=dtype).view(1, -1)
        )
        self.data_std.copy_(
            torch.as_tensor(data_std, device=device, dtype=dtype)
            .clamp(min=1e-6)
            .view(1, -1)
        )

    def encode_sim(self, sim_cond):
        s_norm = (sim_cond - self.sim_mean) / self.sim_std
        h_z = self.z_net(s_norm[:, 0:1])
        h_sim = self.sim_net(s_norm[:, 1:])
        return h_z, h_sim

    def forward(self, sim_cond, data_cond):
        h_z, h_sim = self.encode_sim(sim_cond)
        if data_cond.shape[-1] == self.data_dim:
            d_norm = (data_cond - self.data_mean) / self.data_std
            h_data = self.data_net(d_norm[:, 1:])
        else:
            # Fallback sicuro se chiamato con data_cond == sim_cond (identità)
            h_data = h_sim
        return h_z, h_sim, h_data


class LocalDetectorTransportModel(nn.Module):
    """
    Operatore locale di trasporto fisico v3.2 (ordine gamma -> PSF -> gain):
      1. Compattezza non-lineare gamma (normalizzata al picco, flusso conservato > 1.5 ADU)
         con dispersione stocastica per-cluster (regola Width e core).
      2. PSF anisotropa locale con blend convesso (1 - alpha)*delta + alpha*G(sigma_par, sigma_perp, theta)
         applicata dopo gamma (allunga Length senza essere schiacciata da gamma > 1).
      3. Guadagno positivo ampio [0.061, 16.4] + saturazione locale GEM dipendente da I(x, y).
    """

    def __init__(
        self,
        kernel_size=13,
        cond_dim=64,
        sim_dim=3,
        data_dim=4,
    ):
        super().__init__()
        assert kernel_size % 2 == 1, "kernel_size deve essere dispari"
        self.kernel_size = kernel_size
        self.pad = kernel_size // 2
        self.cond_dim = cond_dim

        self.cond_encoder = ConditionEncoder(
            sim_dim=sim_dim, data_dim=data_dim, emb_dim=cond_dim
        )

        # Parametri medi per condizione (6):
        # [0: raw_gain, 1: raw_alpha_psf, 2: raw_s_par, 3: raw_s_perp, 4: raw_gamma, 5: raw_sat]
        self.mean_net = nn.Sequential(
            nn.Linear(3 * cond_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, 6),
        )

        # Dispersione stocastica per singolo cluster (4):
        # [0: std_log_gain (<=0.04), 1: std_alpha_psf, 2: std_s_par, 3: std_gamma]
        self.std_net = nn.Sequential(
            nn.Linear(3 * cond_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 4),
        )

        self._init_psf_buffers(kernel_size, device=torch.device("cpu"))

        # Inizializzazione vicina all'identità con gradienti vivi
        nn.init.zeros_(self.mean_net[-1].weight)
        nn.init.zeros_(self.mean_net[-1].bias)
        nn.init.zeros_(self.std_net[-1].weight)
        nn.init.zeros_(self.std_net[-1].bias)

    def _init_psf_buffers(self, kernel_size, device):
        pad = kernel_size // 2
        ax = torch.arange(kernel_size, dtype=torch.float32, device=device) - pad
        gy, gx = torch.meshgrid(ax, ax, indexing="ij")
        delta = torch.zeros(
            (1, 1, kernel_size, kernel_size), dtype=torch.float32, device=device
        )
        delta[0, 0, pad, pad] = 1.0
        # meshgrid restituisce viste espanse (stride 0): senza clone()
        # load_state_dict fallisce copiando nel buffer
        self.register_buffer(
            "grid_x", gx.reshape(1, 1, kernel_size, kernel_size).clone()
        )
        self.register_buffer(
            "grid_y", gy.reshape(1, 1, kernel_size, kernel_size).clone()
        )
        self.register_buffer("delta_kernel", delta)

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        gx_key = prefix + "grid_x"
        if gx_key in state_dict:
            expected_k = state_dict[gx_key].shape[-1]
            if expected_k != self.kernel_size:
                self.kernel_size = expected_k
                self.pad = expected_k // 2
                self._init_psf_buffers(expected_k, device=self.grid_x.device)

        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def _build_anisotropic_psf(self, alpha_psf, sigma_par, sigma_perp, theta):
        B = alpha_psf.shape[0]
        cos_t = torch.cos(theta).view(B, 1, 1, 1)
        sin_t = torch.sin(theta).view(B, 1, 1, 1)

        xr = self.grid_x * cos_t + self.grid_y * sin_t
        yr = -self.grid_x * sin_t + self.grid_y * cos_t

        sp = sigma_par.view(B, 1, 1, 1)
        st = sigma_perp.view(B, 1, 1, 1)

        gauss = torch.exp(-0.5 * ((xr / sp) ** 2 + (yr / st) ** 2))
        gauss = gauss / (gauss.sum(dim=(-1, -2), keepdim=True) + 1e-8)

        a = alpha_psf.view(B, 1, 1, 1)
        kernel = (1.0 - a) * self.delta_kernel + a * gauss
        return kernel

    def _convolve_per_cluster(self, img, psf_kernel, chunk_size=128):
        B, _, H, W = img.shape
        img_padded = F.pad(
            img, (self.pad, self.pad, self.pad, self.pad), mode="replicate"
        )
        K2 = self.kernel_size * self.kernel_size
        if B <= chunk_size:
            patches = F.unfold(img_padded, kernel_size=self.kernel_size)
            return F.relu(
                torch.bmm(psf_kernel.view(B, 1, K2), patches).view(B, 1, H, W)
            )
        out_chunks = []
        for i in range(0, B, chunk_size):
            j = min(i + chunk_size, B)
            p_i = F.unfold(img_padded[i:j], kernel_size=self.kernel_size)
            k_i = psf_kernel[i:j].view(j - i, 1, K2)
            out_chunks.append(F.relu(torch.bmm(k_i, p_i).view(j - i, 1, H, W)))
        return torch.cat(out_chunks, dim=0)

    def _apply_transport(self, img, h_z, h_sim, h_data, deterministic=False):
        B = img.shape[0]
        img_pos = F.relu(img)
        feat = torch.cat([h_z, h_sim, h_data], dim=-1)
        mu = self.mean_net(feat)
        std_raw = self.std_net(feat)

        if deterministic:
            eps = torch.zeros((B, 4), device=img.device, dtype=img.dtype)
            theta = torch.zeros((B, 1), device=img.device, dtype=img.dtype)
        else:
            eps = torch.randn((B, 4), device=img.device, dtype=img.dtype)
            theta = (
                torch.rand((B, 1), device=img.device, dtype=img.dtype) * math.pi
            )

        # Dispersioni per singolo cluster:
        # - guadagno strettissimo (evita smearing su log10(Integral))
        # - forma (gamma + PSF) libera di riprodurre l'IQR di Width e Length
        std_log_gain = 0.04 * torch.sigmoid(std_raw[:, 0:1] - 2.0)
        std_alpha = 1.50 * torch.sigmoid(std_raw[:, 1:2] - 1.5)
        std_s_par = 1.20 * torch.sigmoid(std_raw[:, 2:3] - 1.5)
        std_gamma = 0.45 * torch.sigmoid(std_raw[:, 3:4] - 1.5)

        # 1. Prima compattezza gamma (normalizzata al picco, flusso conservato > 1.5 ADU)
        gamma = torch.exp(
            0.85 * torch.tanh(mu[:, 4:5] + std_gamma * eps[:, 3:4])
        ).view(B, 1, 1, 1)
        img_peak = img_pos.amax(dim=(-1, -2), keepdim=True).clamp(min=1e-4)
        u = img_pos / img_peak
        eps_pow = 1e-4
        base_offset = torch.pow(
            torch.tensor(eps_pow, device=img.device, dtype=img.dtype), gamma
        )
        img_gamma = img_peak * F.relu((u + eps_pow).pow(gamma) - base_offset)

        core_mask = 0.02 + 0.98 * torch.sigmoid((img_pos - 1.5) * 5.0)
        flux_in = (img_pos * core_mask).sum(dim=(-1, -2), keepdim=True) + 1e-8
        flux_gamma = (img_gamma * core_mask).sum(dim=(-1, -2), keepdim=True) + 1e-8
        flux_ratio = torch.clamp(flux_in / flux_gamma, min=0.1, max=10.0)
        img_compact = img_gamma * flux_ratio

        # 2. Poi PSF anisotropa locale (centrosimmetrica -> zero shift centroide;
        #    allunga Length senza che gamma > 1 ne schiacci le code)
        alpha_psf = torch.sigmoid(mu[:, 1:2] - 1.5 + std_alpha * eps[:, 1:2])
        sigma_par = 0.45 + 3.05 * torch.sigmoid(
            mu[:, 2:3] + std_s_par * eps[:, 2:3]
        )
        sigma_perp = 0.25 + 1.25 * torch.sigmoid(mu[:, 3:4] - 2.0)

        psf_kernel = self._build_anisotropic_psf(
            alpha_psf, sigma_par, sigma_perp, theta
        )
        img_shaped = self._convolve_per_cluster(img_compact, psf_kernel)

        # 3. Guadagno ampio non saturato [0.061, 16.4] + saturazione locale GEM
        log_gain = 2.8 * torch.tanh(0.4 * mu[:, 0:1]) + std_log_gain * eps[:, 0:1]
        gain = torch.exp(log_gain)

        # saturazione GEM: solo attenuazione (sat_alpha in [0, 0.6]).
        # Con tanh poteva diventare negativa -> amplificazione fino a ~2.9x.
        # Offset -3: a inizializzazione sat_alpha ~ 0.03 (quasi lineare).
        sat_alpha = (0.60 * torch.sigmoid(mu[:, 5:6] - 3.0)).view(B, 1, 1, 1)
        charge_density = img_shaped / 100.0
        sat_denom = torch.clamp(1.0 + sat_alpha * charge_density, min=0.35)
        pred = (gain.view(B, 1, 1, 1) * img_shaped) / sat_denom

        delta_h = pred - img
        return pred, delta_h, gain, psf_kernel

    def forward(
        self,
        sim_img,
        sim_cond,
        data_cond,
        sim_scalars=None,
        compute_identity=False,
    ):
        h_z, h_sim, h_data = self.cond_encoder(sim_cond, data_cond)
        pred, delta_h, gain, psf_kernel = self._apply_transport(
            sim_img, h_z, h_sim, h_data, deterministic=False
        )

        pred_identity = None
        if compute_identity:
            pred_identity, _, _, _ = self._apply_transport(
                sim_img, h_z, h_sim, h_sim, deterministic=True
            )

        return {
            "pred_images": pred,
            "pred_identity": pred_identity,
            "delta_h": delta_h,
            "gain": gain,
            "psf_kernel": psf_kernel,
            "latent": torch.cat([h_z, h_sim, h_data], dim=-1),
        }

    def forward_identity(self, sim_img, sim_cond, sim_scalars=None):
        h_z, h_sim = self.cond_encoder.encode_sim(sim_cond)
        pred_id, _, _, _ = self._apply_transport(
            sim_img, h_z, h_sim, h_sim, deterministic=True
        )
        return pred_id


# v3 accetta (e ignora) gli argomenti nuovi, per usarla con lo stesso codice di training
_v3_forward = LocalDetectorTransportModel.forward


def _v3_forward_compat(self, sim_img, sim_cond, data_cond, sim_scalars=None,
                       compute_identity=False, sim_pos=None):
    return _v3_forward(self, sim_img, sim_cond, data_cond, sim_scalars,
                       compute_identity=compute_identity)


LocalDetectorTransportModel.forward = _v3_forward_compat


# =====================================================================
# 3b. PHYSICS TRANSPORT MODEL (v4): saturazione GEM3 -> guadagno -> ottica
# =====================================================================

# Geometria della camera: 2304 x 2304 pixel, asse ottico al centro.
IMAGE_CENTER = (1152.0, 1152.0)
IMAGE_R_NORM = 1152.0

# Diffusione longitudinale (Tab. 2 del paper sulla simulazione, arXiv 2601.01435):
#   sigma_z = sqrt(sigma_L^2 * z + sigma_L0^2),  sigma_L in mm/sqrt(cm), z in cm
SIGMA_L_MM = 0.100
SIGMA_L0_MM = 0.260


def sigma_z_mm(z_cm):
    return torch.sqrt(SIGMA_L_MM**2 * z_cm.clamp(min=0.0) + SIGMA_L0_MM**2)


def image_second_moments(imgs, noise_threshold=1.5):
    """Centroide e covarianza (pesata con la stessa soglia della loss) [M]."""
    if imgs.ndim == 3:
        imgs = imgs.unsqueeze(1)
    _, _, H, W = imgs.shape
    gx, gy = _get_coord_grid(H, W, imgs.device, imgs.dtype)
    core = F.relu(imgs) * torch.sigmoid((F.relu(imgs) - noise_threshold) * 5.0)
    w = core / (core.sum(dim=(-1, -2), keepdim=True) + 1e-8)
    xm = (w * gx).sum(dim=(-1, -2)).view(-1)
    ym = (w * gy).sum(dim=(-1, -2)).view(-1)
    dx = gx - xm.view(-1, 1, 1, 1)
    dy = gy - ym.view(-1, 1, 1, 1)
    cxx = (w * dx * dx).sum(dim=(-1, -2)).view(-1)
    cyy = (w * dy * dy).sum(dim=(-1, -2)).view(-1)
    cxy = (w * dx * dy).sum(dim=(-1, -2)).view(-1)
    return xm, ym, cxx, cyy, cxy


def radial_frame(pos, center=IMAGE_CENTER):
    """r (pixel) e (cos phi, sin phi) della direzione radiale per ogni cluster."""
    dx = pos[:, 0] - center[0]
    dy = pos[:, 1] - center[1]
    r = torch.sqrt(dx * dx + dy * dy)
    safe = r > 1.0
    c = torch.where(safe, dx / r.clamp(min=1e-6), torch.ones_like(r))
    s = torch.where(safe, dy / r.clamp(min=1e-6), torch.zeros_like(r))
    return r, c, s


def compute_radial_tangential_sizes(imgs, pos, noise_threshold=1.5):
    """
    Dimensioni del cluster lungo la direzione radiale e tangenziale
    dell'immagine della camera: [M, 2] = 2*sqrt(lambda_rad), 2*sqrt(lambda_tan).
    """
    _, _, cxx, cyy, cxy = image_second_moments(imgs, noise_threshold)
    _, c, s = radial_frame(pos)
    l_rad = cxx * c * c + 2.0 * cxy * c * s + cyy * s * s
    l_tan = cxx * s * s - 2.0 * cxy * c * s + cyy * c * c
    return torch.stack(
        [2.0 * torch.sqrt(l_rad.clamp(min=1e-6)), 2.0 * torch.sqrt(l_tan.clamp(min=1e-6))],
        dim=-1,
    )


class PhysicsTransportModel(nn.Module):
    """
    Correzione SIM -> DATI con operatori fisici, nell'ordine della catena:

      1. Saturazione della GEM3 (Eq. 3.8 di arXiv 2601.01435 / Eq. 11 di
         arXiv 2505.06362). La SIM applica G(n) = A g / (1 + beta n (g - 1))
         voxel per voxel; qui si corregge con il rapporto G_dati / G_sim per
         pixel, con densita' rho ~ q / sigma_z(z) (approssimazione 2D del voxel):
             r(rho) = (1 + b_s rho) / (1 + b_s e^delta rho)
         delta = 0 -> identita'; delta < 0 -> i dati saturano meno (amplifica
         i pixel densi), delta > 0 -> saturano di piu'. Limitata in [e^-|d|, e^|d|].
      2. Guadagno globale per condizione (+ piccola dispersione per cluster).
      3. Ottica della camera (non simulata): variazioni ADDITIVE della varianza
         lungo la direzione radiale e tangenziale, Delta_rad(r), Delta_tan(r),
         funzioni della distanza r del cluster dal centro dell'immagine.
         Implementate con un ricampionamento per asse attorno al centroide,
         fattore s = sqrt((lambda + Delta) / lambda) con lambda la varianza del
         cluster lungo quell'asse: per una traccia lunga, lungo la traccia
         lambda >> Delta e s ~ 1 (la lunghezza non cambia), in trasversale
         riceve la stessa correzione degli spot di 55Fe. Flusso conservato.

    Non ci sono operatori di forma "liberi" (gamma, PSF isotropa): la
    correzione SIM -> SIM e' l'identita' per costruzione dei punti 1-2, e
    l'ottica dipende solo dalla posizione sull'immagine.
    """

    model_version = "v4"

    def __init__(self, cond_dim=64, sim_dim=3, data_dim=4, delta_max_px2=25.0,
                 sat_delta_max=2.0, rho_ref=1.0, version="v4",
                 gain_spread_max=None, sat_spread_max=1.0, b_sim=None, sim_D2=None):
        super().__init__()
        # v4  : versione originale (operatori su tutta l'immagine).
        # v4.1: operatori solo sul segnale liscio; le fluttuazioni pixel per
        #       pixel della SIM vengono rimesse scalate come sqrt(S'/S)
        #       (nei cluster Var(N) ~ S, statistica tipo Poisson) per un
        #       fattore globale appreso; saturazione con fluttuazione per
        #       cluster, dispersione del guadagno fino a gain_spread_max,
        #       ottica con Delta(r=0) = 0 per costruzione.
        self.model_version = version
        self.v41 = version != "v4"
        self.gain_spread_max = float(
            gain_spread_max if gain_spread_max is not None else (0.30 if self.v41 else 0.04)
        )
        self.sat_spread_max = float(sat_spread_max)
        if self.v41:
            # scala globale delle fluttuazioni: exp(raw), 1 = come nella SIM
            self.raw_noise_scale = nn.Parameter(torch.tensor(0.0))
        # v4.2: alone ottico (coda larga della PSF della camera, non simulata).
        #   S -> (1 - a) S + a (S * K_sigma_h),  K gaussiana isotropa normalizzata
        #   a(r) = a_max sigmoid(p0 + p1 (r/R)^2), sigma_h = 1.5 + softplus(q) px
        # Non dipende dalle condizioni del gas ne' da z: e' ottica. Aggiunge la
        # stessa varianza a tutti i cluster (non allunga le tracce lunghe in
        # proporzione) e conserva luce e baricentro.
        # v4.7: niente alone. I toy hanno mostrato che alone (a=0.15, sigma 10 px)
        #   e Delta_0 < 0 si compensano sui 55Fe ma estrapolano male con la
        #   densita': allargano troppo i depositi densi e tolgono luce a quelli
        #   deboli. Nei dati ripuliti i profili radiali medi non mostrano alone.
        self.v47 = version not in ("v4", "v4.1", "v4.2", "v4.3", "v4.4", "v4.5", "v4.6")
        self.halo = version not in ("v4", "v4.1") and not self.v47
        # v4.3: saturazione e guadagno vincolati fisicamente
        #   - scala della saturazione della SIM b_sim fissata dalla SIM stessa
        #     (dipendenza da z dell'integrale, vedi estimate_b_sim)
        #   - |delta| <= 0.7 (dati e SIM saturano al piu' un fattore 2 diverso)
        #     con penalita' verso 0; guadagno con penalita' fuori da [0.67, 1.5]
        self.constrained = version not in ("v4", "v4.1", "v4.2")
        if self.constrained:
            self.register_buffer("b_sim_fixed", torch.tensor(float(b_sim if b_sim is not None else 1.0)))
        # v4.4: alone limitato (a <= 0.15, 1.5 <= sigma_h <= 10 px). Senza
        #   limite (v4.2/v4.3) l'alone andava a a=0.30, sigma_h=27 px per
        #   imitare i cluster dei dati con due spot fusi dalla ricostruzione;
        #   tolti quelli (max_secondary_fraction), l'eccesso dei dati a 12-26 px
        #   dal massimo e' ~3-4% della luce.
        self.halo_bounded = self.constrained and version != "v4.3"
        self.halo_a_max = 0.15 if self.halo_bounded else 0.3
        self.halo_sigma_max = 10.0
        self.halo_radius_px = 24
        if self.halo_bounded:
            self.register_buffer("halo_bounds", torch.tensor([self.halo_a_max, self.halo_sigma_max]))
        # v4.5: diffusione trasversa e footprint come nella ricostruzione
        #   - varianza in piu' su entrambi gli assi Delta_diff = Delta_0 + k z
        #     (k per condizione del gas, |k| <= 0.5 px^2/cm; Delta_0 globale,
        #     |Delta_0| <= 8 px^2: parte indipendente da z, GEM/amplificazione).
        #     Delta > 0 = convoluzione gaussiana (fisica: stessa varianza a tutti
        #     i cluster, non allunga le tracce in proporzione); Delta < 0 =
        #     restringimento isotropo con lo stesso ricampionamento dell'ottica.
        #   - fuori dal footprint SIM originale un pixel sopravvive solo se il
        #     segnale supera il bordo debole del cluster (5o percentile del
        #     segnale sul footprint), con fluttuazioni Var = 3.4 S: senza questo
        #     alone e diffusione accendono tutto lo stamp con luce < 1 conteggio,
        #     che nei dati non fa parte del cluster ricostruito.
        self.diffusion = self.halo_bounded and version != "v4.4"
        self.diff_k_max = 0.5
        self.diff0_max = 8.0
        self.footprint_quantile = 0.05
        self.new_pixel_var = 3.4
        # v4.6: spread in z della sorgente e range del fotoelettrone
        #   - z vero = z + dz per cluster, dz ~ N(0, sigma_z), sigma_z in [0, 10] cm
        #     (z vero >= 0.5 cm): diffusione sim_D2 * dz su entrambi gli assi
        #     (sim_D2 = pendenza sigma^2 vs z della SIM) e assorbimento
        #     exp(-dz / lambda). Nei dati la varianza fra cluster della larghezza
        #     ha un eccesso ~costante in z, equivalente a sigma_z ~ 7-9 cm.
        #   - range del fotoelettrone: la SIM e' a 1 atm (20 C), i dati a
        #     P = 0.90-0.92 bar -> tracce piu' lunghe di s = rho_SIM / rho_dati
        #     (x un fattore globale appreso entro +-15%, composizione del gas).
        #     La parte anisotropa (lam_max - lam_min) scala come s^2, lungo l'asse
        #     principale del cluster, SOLO per cluster corti (lunghezza rms
        #     anisotropa <= 6 px pieno, >= 12 px nullo): le tracce lunghe che
        #     attraversano il volume non vengono allungate.
        self.zspread = self.diffusion and version != "v4.5"
        self.sigma_z_max = 10.0
        self.range_extra_max = 0.14
        self.range_gate_px = (6.0, 12.0)
        self.P_sim_bar, self.T_sim_C = 1.01325, 20.0
        if self.zspread:
            self.register_buffer("sim_D2", torch.tensor(float(sim_D2 if sim_D2 is not None else 0.7)))
            self.raw_sigma_z = nn.Parameter(torch.tensor(math.log(0.3 / 0.7)))  # 3 cm
            self.raw_range = nn.Parameter(torch.tensor(0.0))
        if self.diffusion:
            self.register_buffer("diffusion_bounds", torch.tensor([self.diff0_max, self.diff_k_max]))
        # v4.7: immagini SIM grezze in ingresso (con i pixel <= 0 del pedestal):
        #   con la relu prima del modello il pedestal rettificato (~sigma/sqrt(2 pi)
        #   ~ 1.4 conteggi/pixel) finiva nel segnale liscio S e gli operatori lo
        #   spostavano: dominante per tracce deboli (toy MIP). Footprint con soglia
        #   ASSOLUTA come la ricostruzione (S > fp_threshold, dilatato di
        #   fp_dilate px), non relativa al cluster; pixel nuovi con rumore
        #   Var = new_pixel_var * S + pedestal^2.
        self.raw_input = self.v47
        self.fp_threshold = 1.5
        self.fp_dilate = 5
        self.pedestal_sigma = 3.6
        if self.diffusion:
            # parte da Delta_0 = +3 px^2: a Delta = 0 il gradiente e' nullo
            # (relu e nucleo gaussiano con sigma -> 0)
            self.raw_diff0 = nn.Parameter(torch.tensor(math.atanh(3.0 / self.diff0_max)))
        if self.v47:
            self.register_buffer("v47_footprint", torch.tensor([self.fp_threshold, float(self.fp_dilate), self.pedestal_sigma]))
        if self.halo:
            if self.halo_bounded:
                # a ~ 0.06, sigma_h ~ 8 px
                self.raw_halo_a0 = nn.Parameter(torch.tensor(-0.405))
                self.raw_halo_a1 = nn.Parameter(torch.tensor(0.0))
                self.raw_halo_sigma = nn.Parameter(torch.tensor(1.18))
            else:
                # inizializzati dal confronto dei profili radiali dati/SIM degli
                # spot di 55Fe: a ~ 0.12, sigma_h ~ 8 px
                self.raw_halo_a0 = nn.Parameter(torch.tensor(-0.405))
                self.raw_halo_a1 = nn.Parameter(torch.tensor(0.0))
                self.raw_halo_sigma = nn.Parameter(torch.tensor(6.5))
        self.cond_dim = cond_dim
        self.delta_max_px2 = float(delta_max_px2)
        self.sat_delta_max = 0.7 if self.constrained else float(sat_delta_max)

        self.cond_encoder = ConditionEncoder(
            sim_dim=sim_dim, data_dim=data_dim, emb_dim=cond_dim
        )
        # [0: raw log-gain, 1: raw delta saturazione, 2 (v4.5): raw k diffusione]
        self.mean_net = nn.Sequential(
            nn.Linear(3 * cond_dim, 128), nn.SiLU(),
            nn.Linear(128, 128), nn.SiLU(),
            nn.Linear(128, 3 if self.diffusion else 2),
        )
        # dispersione per cluster: [0: log-guadagno, 1 (v4.1): delta saturazione]
        self.std_net = nn.Sequential(
            nn.Linear(3 * cond_dim, 64), nn.SiLU(), nn.Linear(64, 2 if self.v41 else 1)
        )
        # ottica: (r/R, (r/R)^2, z normalizzato) -> (Delta_rad, Delta_tan) [px^2]
        self.optics_net = nn.Sequential(
            nn.Linear(3, 32), nn.SiLU(),
            nn.Linear(32, 32), nn.SiLU(),
            nn.Linear(32, 2),
        )
        # b_s = softplus(raw) (scala della saturazione SIM in unita' di rho_ref)
        self.raw_b_sim = nn.Parameter(torch.tensor(math.log(math.e**0.5 - 1.0)))
        if self.constrained:
            self.raw_b_sim.requires_grad_(False)  # sostituito da b_sim_fixed
        self.register_buffer("rho_ref", torch.tensor(float(rho_ref)))

        for net in (self.mean_net, self.std_net, self.optics_net):
            nn.init.zeros_(net[-1].weight)
            nn.init.zeros_(net[-1].bias)

    # ------------------------------------------------------------------
    def optics_deltas(self, pos, z_cm):
        r, _, _ = radial_frame(pos)
        r_n = r / IMAGE_R_NORM
        z_n = (z_cm - self.cond_encoder.sim_mean[0, 0]) / self.cond_encoder.sim_std[0, 0]
        x = torch.stack([r_n, r_n * r_n, z_n], dim=-1)
        out = self.optics_net(x)
        if self.v41:
            # Delta(r = 0) = 0: al centro (asse ottico) la SIM e' gia' giusta
            x0 = torch.stack([torch.zeros_like(r_n), torch.zeros_like(r_n), z_n], dim=-1)
            out = out - self.optics_net(x0)
        return self.delta_max_px2 * torch.tanh(out)

    @staticmethod
    def split_signal_noise(img, sigma_px=1.0):
        """
        Separa l'immagine del cluster in segnale liscio S >= 0 e fluttuazioni
        N = I - S, entrambi sul footprint del cluster (pixel != 0; il footprint
        ricostruito contiene anche pixel di rumore negativi). S e' una media
        gaussiana normalizzata sul footprint (convoluzione normalizzata), quindi
        ai bordi non e' tirata verso zero dai pixel fuori dal cluster.
        """
        r = int(math.ceil(3 * sigma_px))
        t = torch.arange(-r, r + 1, device=img.device, dtype=img.dtype)
        g = torch.exp(-0.5 * (t / sigma_px) ** 2)
        g = g / g.sum()
        kx = g.view(1, 1, 1, -1)
        ky = g.view(1, 1, -1, 1)
        mask = (img != 0).to(img.dtype)
        num = F.conv2d(F.conv2d(img * mask, kx, padding=(0, r)), ky, padding=(r, 0))
        den = F.conv2d(F.conv2d(mask, kx, padding=(0, r)), ky, padding=(r, 0))
        S = mask * F.relu(num / den.clamp(min=1e-6))
        return S, img * mask - S

    def _apply_optics(self, img, pos, z_cm):
        B, _, H, W = img.shape
        deltas = self.optics_deltas(pos, z_cm)  # [B, 2]
        with torch.no_grad():
            xm, ym, cxx, cyy, cxy = image_second_moments(img)
        _, c, s = radial_frame(pos)
        l_rad = (cxx * c * c + 2 * cxy * c * s + cyy * s * s).clamp(min=0.25)
        l_tan = (cxx * s * s - 2 * cxy * c * s + cyy * c * c).clamp(min=0.25)
        s_rad = torch.sqrt(((l_rad + deltas[:, 0]) / l_rad).clamp(0.36, 2.25))
        s_tan = torch.sqrt(((l_tan + deltas[:, 1]) / l_tan).clamp(0.36, 2.25))

        # mappa uscita -> ingresso: u_in = c + R diag(1/s_rad, 1/s_tan) R^T (u_out - c)
        i_r, i_t = 1.0 / s_rad, 1.0 / s_tan
        m11 = i_r * c * c + i_t * s * s
        m22 = i_r * s * s + i_t * c * c
        m12 = (i_r - i_t) * c * s
        # coordinate normalizzate di affine_grid (align_corners=False), H == W
        cxn = (2.0 * xm + 1.0) / W - 1.0
        cyn = (2.0 * ym + 1.0) / H - 1.0
        tx = cxn - (m11 * cxn + m12 * cyn)
        ty = cyn - (m12 * cxn + m22 * cyn)
        theta = torch.stack(
            [torch.stack([m11, m12, tx], -1), torch.stack([m12, m22, ty], -1)], dim=1
        )
        grid = F.affine_grid(theta, list(img.shape), align_corners=False)
        out = F.grid_sample(img, grid, mode="bilinear", padding_mode="zeros",
                            align_corners=False)
        out = out / (s_rad * s_tan).view(B, 1, 1, 1)
        return out, deltas

    def diffusion_delta(self, mu, z_cm):
        """Varianza aggiunta su entrambi gli assi [px^2] (v4.5)."""
        k = self.diff_k_max * torch.tanh(mu[:, 2])
        d0 = self.diff0_max * torch.tanh(self.raw_diff0)
        return d0 + k * z_cm

    def _apply_diffusion(self, sig, delta):
        """Delta > 0: convoluzione gaussiana per cluster; Delta < 0: restringimento."""
        B, _, H, W = sig.shape
        var_pos = F.relu(delta)
        sigma = torch.sqrt(var_pos + 1e-6)
        R = 12
        t = torch.arange(-R, R + 1, device=sig.device, dtype=sig.dtype)
        g = torch.exp(-0.5 * (t.view(1, -1) / sigma.view(-1, 1).clamp(min=0.05)) ** 2)
        g = g / g.sum(-1, keepdim=True)  # [B, 2R+1]
        x = sig.view(1, B, H, W)
        x = F.conv2d(x, g.view(B, 1, 1, -1), padding=(0, R), groups=B)
        x = F.conv2d(x, g.view(B, 1, -1, 1), padding=(R, 0), groups=B)
        out = x.view(B, 1, H, W)
        neg = F.relu(-delta)
        if bool((neg > 0).any()):
            with torch.no_grad():
                xm, ym, cxx, cyy, cxy = image_second_moments(out)
            # stessa varianza tolta su ciascun asse
            sx = torch.sqrt(((cxx.clamp(min=0.25) - neg) / cxx.clamp(min=0.25)).clamp(0.36, 1.0))
            sy = torch.sqrt(((cyy.clamp(min=0.25) - neg) / cyy.clamp(min=0.25)).clamp(0.36, 1.0))
            ix, iy = 1.0 / sx, 1.0 / sy
            cxn = (2.0 * xm + 1.0) / W - 1.0
            cyn = (2.0 * ym + 1.0) / H - 1.0
            zero = torch.zeros_like(ix)
            theta = torch.stack([torch.stack([ix, zero, cxn * (1 - ix)], -1),
                                 torch.stack([zero, iy, cyn * (1 - iy)], -1)], dim=1)
            grid = F.affine_grid(theta, out.shape, align_corners=False)
            shr = F.grid_sample(out, grid, mode="bilinear", padding_mode="zeros",
                                align_corners=False) / (sx * sy).view(B, 1, 1, 1)
            out = torch.where((neg > 0).view(B, 1, 1, 1), shr, out)
        return out

    def range_scale(self, data_cond):
        """Allungamento del range del fotoelettrone dati/SIM (v4.6)."""
        P = data_cond[:, 1].clamp(min=0.5)
        T = data_cond[:, 2]
        s_rho = (self.P_sim_bar / P) * (T + 273.15) / (self.T_sim_C + 273.15)
        return s_rho * torch.exp(self.range_extra_max * torch.tanh(self.raw_range))

    def _apply_range(self, sig, scale):
        """Scala la parte anisotropa (traccia del fotoelettrone) dei cluster corti."""
        B, _, H, W = sig.shape
        with torch.no_grad():
            xm, ym, cxx, cyy, cxy = image_second_moments(sig)
            tr = 0.5 * (cxx + cyy)
            dd = torch.sqrt((0.5 * (cxx - cyy)) ** 2 + cxy ** 2)
            l_max, l_min = tr + dd, (tr - dd).clamp(min=0.25)
            anis = (l_max - l_min).clamp(min=0.0)
            th = 0.5 * torch.atan2(2 * cxy, cxx - cyy)
            c, s = torch.cos(th), torch.sin(th)
            g0, g1 = self.range_gate_px
            gate = ((g1 - torch.sqrt(anis)) / (g1 - g0)).clamp(0.0, 1.0)
        d_major = gate * (scale * scale - 1.0) * anis
        s1 = torch.sqrt(((l_max.clamp(min=0.25) + d_major) / l_max.clamp(min=0.25)).clamp(0.36, 2.25))
        i1 = 1.0 / s1
        one = torch.ones_like(i1)
        m11 = i1 * c * c + s * s
        m22 = i1 * s * s + c * c
        m12 = (i1 - one) * c * s
        cxn = (2.0 * xm + 1.0) / W - 1.0
        cyn = (2.0 * ym + 1.0) / H - 1.0
        tx = cxn - (m11 * cxn + m12 * cyn)
        ty = cyn - (m12 * cxn + m22 * cyn)
        theta = torch.stack([torch.stack([m11, m12, tx], -1), torch.stack([m12, m22, ty], -1)], dim=1)
        grid = F.affine_grid(theta, list(sig.shape), align_corners=False)
        out = F.grid_sample(sig, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        return out / s1.view(B, 1, 1, 1)

    def _footprint_gate_abs(self, sig, sig0, mask0, noise_scale):
        """
        v4.7: footprint come nella ricostruzione, con soglia assoluta: restano i
        pixel del footprint SIM originale e quelli entro fp_dilate px da un
        pixel con segnale > fp_threshold; i pixel nuovi hanno rumore di
        pedestal e statistico. Lo stesso criterio vale per cluster deboli e densi.
        """
        k = 2 * self.fp_dilate + 1

        def _near(x):
            above = (x > self.fp_threshold).to(x.dtype)
            return F.max_pool2d(above, kernel_size=k, stride=1, padding=self.fp_dilate) > 0

        # solo i pixel che entrano nel footprint PER EFFETTO della correzione:
        # la regola soddisfatta dopo gli operatori ma non prima (identita' -> nessun
        # pixel nuovo, anche se il footprint SIM non coincide con la regola)
        new = (mask0 == 0) & _near(sig) & ~_near(sig0)
        eps = torch.randn_like(sig)
        noise = torch.sqrt(self.new_pixel_var * noise_scale ** 2 * sig.clamp(min=0) + self.pedestal_sigma ** 2) * eps
        out = torch.where(mask0 > 0, sig, torch.where(new, sig + noise, torch.zeros_like(sig)))
        return out, (mask0 > 0) | new

    def _footprint_gate(self, sig, sig_ref, mask0, noise_scale):
        """
        Footprint come nella ricostruzione: dentro il footprint SIM originale
        restano tutti i pixel; fuori solo quelli col segnale sopra il bordo
        debole del cluster, con fluttuazioni Var = new_pixel_var * S.
        """
        B = sig.shape[0]
        # soglia: bordo debole del cluster SIM originale (sig_ref = segnale
        # prima degli operatori), riscalato per il cambio di luce totale
        flat = torch.where(mask0 > 0, sig_ref, torch.full_like(sig_ref, float("nan"))).view(B, -1)
        thr = torch.nan_to_num(torch.nanquantile(flat, self.footprint_quantile, dim=1), nan=1.0)
        scale = sig.sum((1, 2, 3)) / sig_ref.sum((1, 2, 3)).clamp(min=1e-6)
        thr = (thr * scale).clamp(min=0.5).view(B, 1, 1, 1).detach()
        new = (mask0 == 0) & (sig > thr)
        eps = torch.randn_like(sig)
        extra = noise_scale * torch.sqrt(self.new_pixel_var * sig.clamp(min=0)) * eps
        return torch.where(mask0 > 0, sig, torch.where(new, sig + extra, torch.zeros_like(sig)))

    def halo_params(self, r_px):
        a = self.halo_a_max * torch.sigmoid(
            self.raw_halo_a0 + self.raw_halo_a1 * (r_px / IMAGE_R_NORM) ** 2
        )
        if self.halo_bounded:
            sigma_h = 1.5 + (self.halo_sigma_max - 1.5) * torch.sigmoid(self.raw_halo_sigma)
        else:
            sigma_h = 1.5 + F.softplus(self.raw_halo_sigma)
        return a, sigma_h

    def _apply_halo(self, sig, pos):
        B = sig.shape[0]
        if pos is not None:
            r_px, _, _ = radial_frame(pos)
        else:
            r_px = torch.zeros(B, device=sig.device, dtype=sig.dtype)
        a, sigma_h = self.halo_params(r_px)
        R = self.halo_radius_px
        t = torch.arange(-R, R + 1, device=sig.device, dtype=sig.dtype)
        g = torch.exp(-0.5 * (t / sigma_h) ** 2)
        g = g / g.sum()
        blur = F.conv2d(F.conv2d(sig, g.view(1, 1, 1, -1), padding=(0, R)),
                        g.view(1, 1, -1, 1), padding=(R, 0))
        a = a.view(B, 1, 1, 1)
        return (1.0 - a) * sig + a * blur

    def _apply_transport(self, img, sim_cond, h_z, h_sim, h_data, sim_pos=None,
                         deterministic=False, data_cond=None):
        B = img.shape[0]
        if not getattr(self, "raw_input", False):
            img = F.relu(img)  # comportamento storico (v4-v4.6): ingresso rettificato
        img_pos = F.relu(img)
        feat = torch.cat([h_z, h_sim, h_data], dim=-1)
        mu = self.mean_net(feat)
        sd = self.std_net(feat)
        z_cm = sim_cond[:, 0]

        def _noise():
            return (torch.zeros(B, device=img.device, dtype=img.dtype) if deterministic
                    else torch.randn(B, device=img.device, dtype=img.dtype))

        # v4.1: gli operatori agiscono sul segnale liscio; le fluttuazioni pixel
        # per pixel (rumore di pedestal + statistica) della SIM restano invariate
        if self.v41:
            sig, fluct = self.split_signal_noise(img)
            sig0 = sig
        else:
            sig, fluct = img_pos, None

        # 1. saturazione GEM3 (rapporto dati/SIM), con fluttuazione per cluster
        sat_delta = self.sat_delta_max * torch.tanh(mu[:, 1])
        if self.v41:
            std_sat = self.sat_spread_max * torch.sigmoid(sd[:, 1] - 2.0)
            sat_delta = sat_delta + std_sat * _noise()
        b_s = self.b_sim_fixed if self.constrained else F.softplus(self.raw_b_sim)
        rho = sig / (sigma_z_mm(z_cm).view(B, 1, 1, 1) * self.rho_ref)
        ratio = (1.0 + b_s * rho) / (1.0 + b_s * torch.exp(sat_delta).view(B, 1, 1, 1) * rho)
        sig = sig * ratio

        # 2. guadagno
        std_log_gain = self.gain_spread_max * torch.sigmoid(sd[:, 0] - 2.0)
        log_gain = 2.8 * torch.tanh(0.4 * mu[:, 0]) + std_log_gain * _noise()
        gain = torch.exp(log_gain)
        sig = sig * gain.view(B, 1, 1, 1)

        def _gas_effects(sig):
            # range del fotoelettrone (v4.6), poi diffusione trasversa (v4.5)
            # + spread in z della sorgente (v4.6)
            if self.zspread and data_cond is not None:
                sig = self._apply_range(sig, self.range_scale(data_cond))
            if self.diffusion:
                d_var = self.diffusion_delta(mu, z_cm)
                if self.zspread:
                    sigma_z = self.sigma_z_max * torch.sigmoid(self.raw_sigma_z)
                    dz = torch.maximum(sigma_z * _noise(), 0.5 - z_cm)
                    d_var = d_var + self.sim_D2 * dz
                    lam_cm = (sim_cond[:, 2] / 10.0).clamp(min=10.0)
                    sig = sig * torch.exp(-dz / lam_cm).view(B, 1, 1, 1)
                sig = self._apply_diffusion(sig, d_var)
            return sig

        # 3. v4.6: effetti nel gas (range, diffusione) PRIMA dell'ottica
        if self.zspread:
            sig = _gas_effects(sig)

        # 4. ottica (solo se la posizione e' nota)
        if sim_pos is not None:
            sig, deltas = self._apply_optics(sig, sim_pos, z_cm)
        else:
            deltas = torch.zeros((B, 2), device=img.device, dtype=img.dtype)

        # 5. v4.5: diffusione dopo l'ottica (ordine storico, per i checkpoint v4.5)
        if self.diffusion and not self.zspread:
            sig = _gas_effects(sig)

        # 6. alone ottico (v4.2)
        if self.halo:
            sig = self._apply_halo(sig, sim_pos)

        if self.v41:
            # fluttuazioni ~ sqrt(segnale): scala locale sqrt(S'/S) sul footprint
            # originale, per il fattore globale appreso
            r_loc = torch.where(sig0 > 0.5, sig / sig0.clamp(min=0.5),
                                torch.ones_like(sig0)).clamp(0.25, 4.0)
            nsc = torch.exp(self.raw_noise_scale)
            if self.v47:
                mask0 = (img != 0).to(img.dtype)
                sig, fp = self._footprint_gate_abs(sig, sig0, mask0, nsc)
                pred = F.relu(torch.where(fp, sig + nsc * fluct * torch.sqrt(r_loc), torch.zeros_like(sig)))
            else:
                if self.diffusion:
                    mask0 = (img != 0).to(img.dtype)
                    sig = self._footprint_gate(sig, sig0, mask0, nsc)
                pred = F.relu(sig + nsc * fluct * torch.sqrt(r_loc))
        else:
            pred = sig

        return pred, gain.view(B, 1), deltas, sat_delta

    def forward(self, sim_img, sim_cond, data_cond, sim_scalars=None,
                compute_identity=False, sim_pos=None):
        h_z, h_sim, h_data = self.cond_encoder(sim_cond, data_cond)
        pred, gain, deltas, sat_delta = self._apply_transport(
            sim_img, sim_cond, h_z, h_sim, h_data, sim_pos=sim_pos, data_cond=data_cond
        )
        return {
            "pred_images": pred,
            # SIM -> SIM e' l'identita' per costruzione: niente loss di identita'
            "pred_identity": None,
            "delta_h": pred - F.relu(sim_img),
            "gain": gain,
            "psf_kernel": None,
            "optics_deltas": deltas,
            "sat_delta": sat_delta,
            "latent": torch.cat([h_z, h_sim, h_data], dim=-1),
        }

    def forward_identity(self, sim_img, sim_cond, sim_scalars=None):
        return sim_img

    def prior_loss(self, out, w_delta=100.0, w_gain=200.0):
        """
        v4.3: penalita' fisiche su saturazione e guadagno.
          w_delta * <delta^2>              (dati ~ SIM in saturazione)
          w_gain * <relu(|ln g| - 0.4)^2>  (guadagno entro ~[0.67, 1.5])
        """
        if not self.constrained:
            return None
        d = out["sat_delta"]
        lg = torch.log(out["gain"].clamp(min=1e-6))
        return (w_delta * (d * d).mean()
                + w_gain * (F.relu(lg.abs() - 0.4) ** 2).mean())

    @torch.no_grad()
    def condition_summary(self, sim_key, data_key):
        """Parametri appresi per una coppia di condizioni (per il log)."""
        dev = self.raw_b_sim.device
        sc = torch.tensor([sim_key], dtype=torch.float32, device=dev)
        dc = torch.tensor([data_key], dtype=torch.float32, device=dev)
        h_z, h_sim, h_data = self.cond_encoder(sc, dc)
        feat = torch.cat([h_z, h_sim, h_data], dim=-1)
        mu = self.mean_net(feat)[0]
        sd = self.std_net(feat)[0]
        b_now = (self.b_sim_fixed.item() if getattr(self, "constrained", False)
                 else F.softplus(self.raw_b_sim).item())
        txt = (f"z={sim_key[0]:g}: b_sim={b_now:.2f} sat δ={self.sat_delta_max * math.tanh(mu[1].item()):+.3f} "
               f"gain={math.exp(2.8 * math.tanh(0.4 * mu[0].item())):.3f} "
               f"σ_lngain={self.gain_spread_max * torch.sigmoid(sd[0] - 2.0).item():.3f}")
        if self.v41:
            txt += (f" σ_δ={self.sat_spread_max * torch.sigmoid(sd[1] - 2.0).item():.3f}"
                    f" noise×{math.exp(self.raw_noise_scale.item()):.3f}")
        if getattr(self, "diffusion", False):
            k = self.diff_k_max * math.tanh(mu[2].item())
            d0 = self.diff0_max * math.tanh(self.raw_diff0.item())
            txt += f" Δ_diff={d0:+.2f}{k:+.3f}·z ({d0 + k * sim_key[0]:+.1f}px²)"
        if getattr(self, "zspread", False):
            sz = self.sigma_z_max * torch.sigmoid(self.raw_sigma_z).item()
            rs = self.range_scale(dc)[0].item()
            txt += f" σ_z={sz:.2f}cm range×{rs:.3f}"
        if self.halo:
            rr = torch.tensor([0.0, 900.0], device=dev)
            a, sh = self.halo_params(rr)
            txt += f" halo a(r=0/900)={a[0].item():.3f}/{a[1].item():.3f} σ_h={sh.item():.2f}px"
        return txt


# Alias usato da validation.py e dagli script di application
CygnoTransportModel = PhysicsTransportModel


def estimate_rho_ref(dataset, n_max=4000, seed=0):
    """Scala di densita': mediana di (pixel massimo) / sigma_z(z) sui cluster SIM."""
    sim_dict = getattr(dataset, "sim_dict", None)
    if not sim_dict:
        return 1.0
    rng = np.random.RandomState(seed)
    vals = []
    keys = list(sim_dict.keys())
    per_key = max(1, n_max // max(len(keys), 1))
    for k in keys:
        cl = sim_dict[k]
        if not cl:
            continue
        for i in rng.choice(len(cl), min(per_key, len(cl)), replace=False):
            q = cl[i].pix[:, 2]
            if len(q):
                sz = math.sqrt(SIGMA_L_MM**2 * max(float(k[0]), 0.0) + SIGMA_L0_MM**2)
                vals.append(float(np.max(q)) / sz)
    return float(np.median(vals)) if vals else 1.0


def estimate_b_sim(dataset, rho_ref, n_per_key=120, max_keys=80, seed=0,
                   grid=None, device="cpu"):
    """
    Scala della saturazione nella SIM (in unita' di rho_ref), dalla SIM stessa:
    la luce "desaturata" I_u = sum S (1 + b rho) deve seguire solo
    l'assorbimento in deriva, I_u(z) ~ exp(-z / lambda), per ogni (alpha,
    lambda) della SIM. Si sceglie b che minimizza la dispersione di
    ln I_u + z/lambda attorno alla media di ogni gruppo (alpha, lambda).
    """
    sim_dict = getattr(dataset, "sim_dict", None)
    if not sim_dict:
        return 1.0
    rng = np.random.RandomState(seed)
    keys = [k for k in sim_dict if sim_dict[k]]
    if len(keys) > max_keys:
        keys = [keys[i] for i in rng.choice(len(keys), max_keys, replace=False)]
    groups = {}
    for k in keys:
        cl = sim_dict[k]
        idx = rng.choice(len(cl), min(n_per_key, len(cl)), replace=False)
        img = torch.stack([torch.as_tensor(np.asarray(cl[i].to_image(64), dtype=np.float32))
                           for i in idx]).unsqueeze(1).to(device)
        S, _ = PhysicsTransportModel.split_signal_noise(F.relu(img))
        rho = S / (sigma_z_mm(torch.tensor(float(k[0]), device=device)) * rho_ref)
        lam_cm = float(k[2]) / 10.0 if len(k) > 2 and k[2] > 0 else 145.0
        groups.setdefault(tuple(k[1:]), []).append((float(k[0]), lam_cm, S, rho))
    if grid is None:
        grid = np.concatenate([[0.0], np.logspace(-1, np.log10(30.0), 40)])
    best = None
    for b in grid:
        res = []
        for rows in groups.values():
            y = np.array([math.log(float(torch.median((S * (1.0 + b * rho)).flatten(1).sum(1)).clamp(min=1e-6)))
                          + z / lam for z, lam, S, rho in rows])
            if len(y) > 1:
                res.append(y - y.mean())
        if not res:
            return 1.0
        rms = float(np.sqrt(np.mean(np.concatenate(res) ** 2)))
        if best is None or rms < best[1]:
            best = (float(b), rms)
    print(f"b_sim dalla SIM: {best[0]:.2f} (rms di ln I_desat + z/lambda = {best[1]:.3f}, "
          f"{len(keys)} chiavi SIM)")
    return best[0]


def estimate_sim_D2(dataset, n_per_key=150, max_keys=80, seed=0):
    """
    Pendenza della varianza trasversa (autovalore minore, per asse) con z nella
    SIM [px^2/cm]: mediana per chiave, retta in z per ogni (alpha, lambda),
    media delle pendenze.
    """
    sim_dict = getattr(dataset, "sim_dict", None)
    if not sim_dict:
        return 0.7
    rng = np.random.RandomState(seed)
    keys = [k for k in sim_dict if sim_dict[k]]
    if len(keys) > max_keys:
        keys = [keys[i] for i in rng.choice(len(keys), max_keys, replace=False)]
    groups = {}
    for k in keys:
        cl = sim_dict[k]
        idx = rng.choice(len(cl), min(n_per_key, len(cl)), replace=False)
        img = torch.stack([torch.as_tensor(np.asarray(cl[i].to_image(64), dtype=np.float32))
                           for i in idx]).unsqueeze(1)
        _, _, cxx, cyy, cxy = image_second_moments(F.relu(img))
        tr, dd = 0.5 * (cxx + cyy), torch.sqrt((0.5 * (cxx - cyy)) ** 2 + cxy ** 2)
        groups.setdefault(tuple(k[1:]), []).append((float(k[0]), float(torch.median(tr - dd))))
    slopes = []
    for rows in groups.values():
        zs = np.array([r[0] for r in rows])
        if len(np.unique(zs)) >= 2:
            slopes.append(np.polyfit(zs, [r[1] for r in rows], 1)[0])
    D2 = float(np.mean(slopes)) if slopes else 0.7
    print(f"D^2 della SIM: {D2:.3f} px^2/cm per asse ({len(slopes)} gruppi (alpha, lambda))")
    return D2


def checkpoint_model_version(ckpt):
    if isinstance(ckpt, dict) and "model_version" in ckpt:
        return ckpt["model_version"]
    sd = _extract_state_dict(ckpt) if isinstance(ckpt, dict) else {}
    if "v47_footprint" in sd:
        return "v4.7"
    if "sim_D2" in sd:
        return "v4.6"
    if "diffusion_bounds" in sd:
        return "v4.5"
    if "halo_bounds" in sd:
        return "v4.4"
    if "b_sim_fixed" in sd:
        return "v4.3"
    if "raw_halo_sigma" in sd:
        return "v4.2"
    if "raw_noise_scale" in sd:
        return "v4.1"
    return "v4" if any(k.startswith("optics_net") for k in sd) else "v3"


def build_model_from_dataset(
    dataset, device, loader=None, kernel_size=13, cond_dim=64, model_version="v4.7"
):
    sim_mean, sim_std, data_mean, data_std = _compute_condition_stats(
        dataset, loader=loader
    )
    if model_version in ("v4", "v4.1", "v4.2", "v4.3", "v4.4", "v4.5", "v4.6", "v4.7"):
        ds_obj = dataset if not isinstance(dataset, str) else getattr(loader, "dataset", None)
        rho_ref = estimate_rho_ref(ds_obj) if ds_obj is not None else 1.0
        b_sim = None
        if model_version in ("v4.3", "v4.4", "v4.5", "v4.6", "v4.7") and ds_obj is not None:
            b_sim = estimate_b_sim(ds_obj, rho_ref)
        sim_D2 = None
        if model_version in ("v4.6", "v4.7") and ds_obj is not None:
            sim_D2 = estimate_sim_D2(ds_obj)
        model = PhysicsTransportModel(
            cond_dim=cond_dim,
            sim_dim=len(sim_mean),
            data_dim=len(data_mean),
            rho_ref=rho_ref,
            version=model_version,
            b_sim=b_sim,
            sim_D2=sim_D2,
        ).to(device)
    else:
        model = LocalDetectorTransportModel(
            kernel_size=kernel_size,
            cond_dim=cond_dim,
            sim_dim=len(sim_mean),
            data_dim=len(data_mean),
        ).to(device)
    model.cond_encoder.set_normalization(sim_mean, sim_std, data_mean, data_std)
    return model


# =====================================================================
# 4. LOSS FUNCTION & WEIGHTS
# =====================================================================

def get_loss_weights(epoch, total_epochs=50):
    """
    Pesi costanti tra le epoche: garantiscono convergenza monotona di `total`
    e salvataggio corretto del miglior checkpoint in `best_model.pt`.
    """
    return {
        "mmd_shape_1d": 200.0,
        "radial": 100.0,
        "geometry_1d": 150.0,
        "integral": 1500.0,
        "mmd_physics": 60.0,
        "centroid": 50.0,
        # v4: niente ancoraggio alla forma SIM (penalizzava proprio la
        # correzione ottica) e niente identita' (SIM->SIM e' l'identita' per
        # costruzione nel modello fisico)
        "shape_anchor": 0.0,
        "transport": 0.0,
        "identity": 0.0,
        # dimensioni radiale/tangenziale rispetto al centro dell'immagine
        "rad_tan": 150.0,
    }


def compute_cygno_loss(
    pred,
    delta_h,
    loss_weights,
    pred_identity=None,
    sim_images=None,
    data_images=None,
    noise_threshold=1.5,
    batch_shape=None,
    sim_pos=None,
    data_pos=None,
):
    """
    sim_pos / data_pos: posizioni [M, 2] dei cluster sull'immagine (per pred si
    usano quelle dei cluster SIM, la correzione non sposta i cluster).
    Se date, aggiunge il confronto delle dimensioni radiale e tangenziale.
    """
    pred_clamped = F.relu(pred)
    data_clamped = F.relu(data_images)
    sim_clamped = F.relu(sim_images) if sim_images is not None else None

    # Maschera differenziabile coerente con la zero-suppression dei dati reali
    pred_core = pred_clamped * torch.sigmoid(
        (pred_clamped - noise_threshold) * 5.0
    )
    data_core = data_clamped * torch.sigmoid(
        (data_clamped - noise_threshold) * 5.0
    )
    sim_core = (
        sim_clamped * torch.sigmoid((sim_clamped - noise_threshold) * 5.0)
        if sim_clamped is not None
        else None
    )

    pred_n = pred_core / (pred_core.sum(dim=(-1, -2), keepdim=True) + 1e-8)
    data_n = data_core / (data_core.sum(dim=(-1, -2), keepdim=True) + 1e-8)
    sim_n = (
        sim_core / (sim_core.sum(dim=(-1, -2), keepdim=True) + 1e-8)
        if sim_core is not None
        else None
    )

    prof_pred = extract_profiles_with_diagonals(pred_n)
    prof_target = extract_profiles_with_diagonals(data_n)
    rad_pred = compute_radial_profile(pred_core, num_bins=16)
    rad_target = compute_radial_profile(data_core, num_bins=16)

    pred_physics_feat = compute_physical_scalars_from_image(
        pred_clamped, noise_threshold=noise_threshold
    )
    target_physics_feat = compute_physical_scalars_from_image(
        data_clamped, noise_threshold=noise_threshold
    )

    # Normalizzazione globale stabile per MMD sulle osservabili fisiche
    feat_mean = target_physics_feat.mean(dim=0, keepdim=True)
    feat_std = target_physics_feat.std(dim=0, keepdim=True) + 1e-5
    pred_feat_norm = (pred_physics_feat - feat_mean) / feat_std
    target_feat_norm = (target_physics_feat - feat_mean) / feat_std

    if batch_shape is not None:
        B, N = batch_shape
        prof_pred_g = prof_pred.view(B, N, -1)
        prof_target_g = prof_target.view(B, N, -1)
        rad_pred_g = rad_pred.view(B, N, -1)
        rad_target_g = rad_target.view(B, N, -1)
        p_phys_g = pred_physics_feat.view(B, N, -1)
        t_phys_g = target_physics_feat.view(B, N, -1)
        p_fn_g = pred_feat_norm.view(B, N, -1)
        t_fn_g = target_feat_norm.view(B, N, -1)
    else:
        prof_pred_g, prof_target_g = prof_pred, prof_target
        rad_pred_g, rad_target_g = rad_pred, rad_target
        p_phys_g, t_phys_g = pred_physics_feat, target_physics_feat
        p_fn_g, t_fn_g = pred_feat_norm, target_feat_norm

    L_mmd_shape_1d = compute_mmd_loss(
        prof_pred_g, prof_target_g, sigmas=(0.05, 0.1, 0.25, 0.5, 1.0)
    )
    L_radial = compute_mmd_loss(
        rad_pred_g, rad_target_g, sigmas=(0.01, 0.05, 0.1, 0.2)
    )

    if sim_n is not None and loss_weights.get("shape_anchor", 0.0) > 0.0:
        weight_mask = 1.0 + 10.0 * (
            sim_n / (sim_n.amax(dim=(-1, -2), keepdim=True) + 1e-8)
        )
        L_shape_anchor = (weight_mask * torch.abs(pred_n - sim_n)).mean()
    else:
        L_shape_anchor = torch.tensor(0.0, device=pred.device)

    if sim_clamped is not None:
        pred_c = compute_centroids(pred_clamped, noise_threshold=noise_threshold)
        sim_c = compute_centroids(sim_clamped, noise_threshold=noise_threshold)
        L_centroid = F.mse_loss(pred_c, sim_c)
    else:
        L_centroid = torch.tensor(0.0, device=pred.device)

    # Wasserstein 1D per singola condizione fisica (L1 + MSE su logInt per centraggio fine)
    L_integral = wasserstein_1d_loss(
        p_phys_g[..., 0], t_phys_g[..., 0], mode="l1"
    ) + 5.0 * wasserstein_1d_loss(
        p_phys_g[..., 0], t_phys_g[..., 0], mode="mse"
    )
    L_length = wasserstein_1d_loss(
        p_phys_g[..., 1], t_phys_g[..., 1], mode="l1"
    )
    L_width = wasserstein_1d_loss(
        p_phys_g[..., 2], t_phys_g[..., 2], mode="l1"
    )
    L_eccentricity = wasserstein_1d_loss(
        p_phys_g[..., 6], t_phys_g[..., 6], mode="l1"
    )
    L_rel_peak = wasserstein_1d_loss(
        p_phys_g[..., 7], t_phys_g[..., 7], mode="l1"
    )
    # Ogni termine diviso per la dispersione dei DATI nel batch: senza questa
    # normalizzazione il picco relativo (valori ~0.02-0.05) non pesava quasi
    # nulla rispetto a length/width in pixel.
    def _sd(k):
        return t_phys_g[..., k].detach().std() + 1e-6
    L_geometry_1d = (
        L_length / _sd(1) + L_width / _sd(2)
        + L_eccentricity / _sd(6) + 2.0 * L_rel_peak / _sd(7)
    )

    L_mmd_physics = compute_mmd_loss(
        p_fn_g, t_fn_g, sigmas=(0.5, 1.0, 2.0)
    )

    if sim_pos is not None and data_pos is not None:
        rt_pred = compute_radial_tangential_sizes(pred_clamped, sim_pos, noise_threshold)
        rt_data = compute_radial_tangential_sizes(data_clamped, data_pos, noise_threshold)
        if batch_shape is not None:
            rt_pred = rt_pred.view(B, N, 2)
            rt_data = rt_data.view(B, N, 2)
        L_rad_tan = wasserstein_1d_loss(
            rt_pred[..., 0], rt_data[..., 0], mode="l1"
        ) + wasserstein_1d_loss(rt_pred[..., 1], rt_data[..., 1], mode="l1")
    else:
        L_rad_tan = torch.tensor(0.0, device=pred.device)

    if sim_clamped is not None and loss_weights.get("transport", 0.0) > 0.0:
        sim_peak = sim_clamped.amax(dim=(-1, -2), keepdim=True) + 1e-6
        L_transport = ((delta_h / sim_peak) ** 2).mean()
    else:
        L_transport = torch.tensor(0.0, device=pred.device)

    if (
        pred_identity is not None
        and sim_clamped is not None
        and loss_weights.get("identity", 0.0) > 0.0
    ):
        id_clamped = F.relu(pred_identity)
        id_core = id_clamped * torch.sigmoid(
            (id_clamped - noise_threshold) * 5.0
        )
        id_n = id_core / (id_core.sum(dim=(-1, -2), keepdim=True) + 1e-8)
        sim_int = torch.log10(sim_core.sum(dim=(-1, -2)).squeeze(-1) + 1.0)
        id_int = torch.log10(id_core.sum(dim=(-1, -2)).squeeze(-1) + 1.0)
        L_identity = 100.0 * F.l1_loss(id_n, sim_n) + F.mse_loss(id_int, sim_int)
    else:
        L_identity = torch.tensor(0.0, device=pred.device)

    w = loss_weights
    total_loss = (
        w["mmd_shape_1d"] * L_mmd_shape_1d
        + w["radial"] * L_radial
        + w["shape_anchor"] * L_shape_anchor
        + w["centroid"] * L_centroid
        + w["integral"] * L_integral
        + w["geometry_1d"] * L_geometry_1d
        + w["mmd_physics"] * L_mmd_physics
        + w["transport"] * L_transport
        + w["identity"] * L_identity
        + w.get("rad_tan", 0.0) * L_rad_tan
    )

    info = {
        "total": total_loss.item(),
        "mmd_shape_1d": (w["mmd_shape_1d"] * L_mmd_shape_1d).item(),
        "radial": (w["radial"] * L_radial).item(),
        "shape_anchor": (w["shape_anchor"] * L_shape_anchor).item(),
        "centroid": (w["centroid"] * L_centroid).item(),
        "integral": (w["integral"] * L_integral).item(),
        "geometry_1d": (w["geometry_1d"] * L_geometry_1d).item(),
        "mmd_physics": (w["mmd_physics"] * L_mmd_physics).item(),
        "transport": (w["transport"] * L_transport).item(),
        "identity": (w["identity"] * L_identity).item(),
        "rad_tan": (w.get("rad_tan", 0.0) * L_rad_tan).item(),
    }

    return total_loss, info


# =====================================================================
# 5. TRAINING & PLOTTING ROUTINES
# =====================================================================

def _prepare_batch(batch, device):
    # SIM grezza (pixel <= 0 inclusi): il modello rettifica da se' se serve
    sim_images = batch["sim_images"].to(device)
    data_images = F.relu(batch["data_images"]).to(device)
    sim_cond = batch["sim_cond"].to(device)
    data_cond = batch["data_cond"].to(device)
    sim_scalars_phys = batch["sim_scalars"].to(device)

    B, N, H, W = sim_images.shape
    s_img = sim_images.reshape(B * N, 1, H, W)
    d_img = data_images.reshape(B * N, 1, H, W)
    s_cond = (
        sim_cond.reshape(B * N, -1)
        if sim_cond.ndim == 3
        else sim_cond.repeat_interleave(N, dim=0)
    )
    d_cond = (
        data_cond.reshape(B * N, -1)
        if data_cond.ndim == 3
        else data_cond.repeat_interleave(N, dim=0)
    )
    s_scal = sim_scalars_phys.reshape(B * N, -1)
    s_pos = batch["sim_pos"].reshape(B * N, 2).to(device) if "sim_pos" in batch else None
    d_pos = batch["data_pos"].reshape(B * N, 2).to(device) if "data_pos" in batch else None
    return s_img, d_img, s_cond, d_cond, s_scal, (B, N), s_pos, d_pos


@contextmanager
def _fixed_torch_seed(seed, device):
    """Fissa il rumore (eps, theta) del modello e poi ripristina lo stato RNG."""
    cpu_state = torch.get_rng_state()
    dev_state = None
    if device.type == "cuda":
        dev_state = torch.cuda.get_rng_state(device)
    elif device.type == "mps" and hasattr(torch, "mps"):
        dev_state = torch.mps.get_rng_state()
    torch.manual_seed(seed)
    try:
        yield
    finally:
        torch.set_rng_state(cpu_state)
        if dev_state is not None:
            if device.type == "cuda":
                torch.cuda.set_rng_state(dev_state, device)
            else:
                torch.mps.set_rng_state(dev_state)


def _add_prior_loss(model, out, loss, info):
    """Aggiunge le penalita' fisiche del modello (se ne ha) a loss e info."""
    prior = model.prior_loss(out) if hasattr(model, "prior_loss") else None
    if prior is None:
        return loss
    info["prior"] = prior.item()
    info["total"] = info["total"] + prior.item()
    return loss + prior


def evaluate_epoch(model, dataloader, loss_weights, device, seed=2024):
    """
    Loss sul validation set fisso: stessi cluster e stesso rumore a ogni epoca,
    quindi le variazioni riflettono solo il modello.
    """
    model.eval()
    stats = defaultdict(float)
    steps = 0
    with torch.no_grad(), _fixed_torch_seed(seed, device):
        for batch in dataloader:
            s_img, d_img, s_cond, d_cond, s_scal, bshape, s_pos, d_pos = _prepare_batch(
                batch, device
            )
            out = model(s_img, s_cond, d_cond, s_scal, compute_identity=True, sim_pos=s_pos)
            loss_eval, info_batch = compute_cygno_loss(
                pred=out["pred_images"],
                delta_h=out["delta_h"],
                loss_weights=loss_weights,
                pred_identity=out["pred_identity"],
                sim_images=s_img,
                data_images=d_img,
                batch_shape=bshape,
                sim_pos=s_pos,
                data_pos=d_pos,
            )
            _add_prior_loss(model, out, loss_eval, info_batch)
            for k, v in info_batch.items():
                stats[k] += v
            steps += 1
    for k in stats:
        stats[k] /= max(steps, 1)
    return dict(stats)


def train_epoch(
    model, dataloader, optimizer, loss_weights, device, max_batches=80
):
    model.train()
    stats = defaultdict(float)
    steps = 0

    for ibatch, batch in enumerate(dataloader):
        if max_batches is not None and ibatch >= max_batches:
            break
        if ibatch % 10 == 0:
            print(f"\t\t  running ibatch {ibatch}...", flush=True)

        s_img, d_img, s_cond, d_cond, s_scal, (B, N), s_pos, d_pos = _prepare_batch(
            batch, device
        )

        optimizer.zero_grad()

        out = model(s_img, s_cond, d_cond, s_scal, compute_identity=True, sim_pos=s_pos)
        loss_batch, info_batch = compute_cygno_loss(
            pred=out["pred_images"],
            delta_h=out["delta_h"],
            loss_weights=loss_weights,
            pred_identity=out["pred_identity"],
            sim_images=s_img,
            data_images=d_img,
            batch_shape=(B, N),
            sim_pos=s_pos,
            data_pos=d_pos,
        )
        loss_batch = _add_prior_loss(model, out, loss_batch, info_batch)

        loss_batch.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

        for k, v in info_batch.items():
            stats[k] += v
        steps += 1

    for k in stats:
        stats[k] /= max(steps, 1)

    return dict(stats)


def plot_training_history(history, output_dir="plots"):
    if not history:
        return
    os.makedirs(output_dir, exist_ok=True)

    # le curve val_<k> vanno sovrapposte al pannello <k>
    keys = [
        k for k in history.keys()
        if len(history[k]) > 0 and not k.startswith("val_")
    ]
    n_keys = len(keys)
    if n_keys == 0:
        return

    ncols = 3
    nrows = math.ceil(n_keys / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 3.6 * nrows))
    axes = np.atleast_1d(axes).reshape(-1)

    for idx, k in enumerate(keys):
        ax = axes[idx]
        vals = history[k]
        ax.plot(range(len(vals)), vals, linewidth=2, label="train")
        vvals = history.get(f"val_{k}", [])
        if len(vvals) > 0:
            ax.plot(range(len(vvals)), vvals, linewidth=2, linestyle="--", label="val")
            ax.legend(fontsize=8)
        ax.set_title(k, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(True, alpha=0.3, linestyle="--")

    for idx in range(n_keys, len(axes)):
        axes[idx].axis("off")

    plt.tight_layout()
    out_path = os.path.join(output_dir, "training_losses.png")
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Salvato andamento loss in: {out_path}")


def _get_root_colz_cmap():
    root_colors = [
        "#000099",  # blu scuro
        "#0000ff",  # blu
        "#007fff",  # azzurro
        "#00ffff",  # ciano
        "#00ff7f",  # verde acqua
        "#00ff00",  # verde
        "#7fff00",  # verde lime
        "#ffff00",  # giallo
        "#ff7f00",  # arancione
        "#ff0000",  # rosso
    ]
    cmap = LinearSegmentedColormap.from_list("root_colz", root_colors, N=256)
    cmap.set_under("white")
    return cmap


def plot_10_clusters_comparison(
    model,
    dataset,
    device,
    plotdir="plots",
    n_clusters=32,
    fallback_loader=None,
    shuffle=True,
):
    model.eval()
    if isinstance(dataset, str):
        _, test_loader = build_dataloader(
            dataset,
            batch_size=10,
            n_clusters=n_clusters,
            shuffle=shuffle,
            is_test=True,
            num_workers=0,
        )
    elif dataset is not None and hasattr(dataset, "sim_dict"):
        test_loader = DataLoader(
            dataset,
            batch_size=10,
            shuffle=shuffle,
            num_workers=0,
            pin_memory=False,
            collate_fn=make_cygno_collate_fn(dataset),
        )
    elif fallback_loader is not None:
        test_loader = fallback_loader
    else:
        return

    samples = []
    with torch.no_grad():
        for batch in test_loader:
            sim_images = batch["sim_images"].to(device)
            data_images = F.relu(batch["data_images"]).to(device)
            sim_cond = batch["sim_cond"].to(device)
            data_cond = batch["data_cond"].to(device)
            sim_scalars = batch["sim_scalars"].to(device)

            B, N, H, W = sim_images.shape
            for b in range(B):
                s_img = sim_images[b].unsqueeze(1)
                s_c_1d = sim_cond[b, 0] if sim_cond.ndim == 3 else sim_cond[b]
                d_c_1d = data_cond[b, 0] if data_cond.ndim == 3 else data_cond[b]
                s_cond = s_c_1d.unsqueeze(0).repeat(N, 1)
                d_cond = d_c_1d.unsqueeze(0).repeat(N, 1)
                s_scal = sim_scalars[b]
                s_pos = batch["sim_pos"][b].to(device) if "sim_pos" in batch else None

                out = model(s_img, s_cond, d_cond, s_scal, sim_pos=s_pos)
                pred_img = F.relu(out["pred_images"])
                gain_val = out["gain"][0].item()

                samples.append(
                    (
                        F.relu(sim_images[b, 0]).cpu(),
                        pred_img[0, 0].cpu(),
                        data_images[b, 0].cpu(),
                        s_c_1d.cpu().numpy(),
                        d_c_1d.cpu().numpy(),
                        gain_val,
                    )
                )
                if len(samples) >= 10:
                    break
            if len(samples) >= 10:
                break

    n_to_plot = len(samples)
    if n_to_plot == 0:
        return

    cmap_colz = _get_root_colz_cmap()
    fig, axes = plt.subplots(3, n_to_plot, figsize=(3.1 * n_to_plot, 10.2))
    if n_to_plot == 1:
        axes = axes.reshape(3, 1)

    for b, (s_im, p_im, d_im, s_c, d_c, g_val) in enumerate(samples):
        vmax = max(s_im.max().item(), p_im.max().item(), d_im.max().item(), 1.0)

        im0 = axes[0, b].imshow(
            s_im, origin="lower", cmap=cmap_colz, vmin=1e-3, vmax=vmax
        )
        axes[0, b].set_title(f"SIM (Ex {b})", fontsize=10)
        plt.colorbar(im0, ax=axes[0, b], fraction=0.046, pad=0.04)
        axes[0, b].text(
            0.5,
            -0.22,
            f"z={s_c[0]:.1f}cm,\n$\\alpha$={s_c[1]:.4f},\n$\\lambda$={s_c[2]:.0f}mm",
            transform=axes[0, b].transAxes,
            ha="center",
            va="top",
            fontsize=8.5,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.85),
        )

        im1 = axes[1, b].imshow(
            p_im, origin="lower", cmap=cmap_colz, vmin=1e-3, vmax=vmax
        )
        axes[1, b].set_title(f"CORR (g={g_val:.2f})", fontsize=10)
        plt.colorbar(im1, ax=axes[1, b], fraction=0.046, pad=0.04)
        axes[1, b].text(
            0.5,
            -0.22,
            f"z={d_c[0]:.1f}cm,\nP={d_c[1]:.3f}bar,\nT={d_c[2]:.1f},\nH={d_c[3]:.1f}ppk",
            transform=axes[1, b].transAxes,
            ha="center",
            va="top",
            fontsize=8.5,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.85),
        )

        im2 = axes[2, b].imshow(
            d_im, origin="lower", cmap=cmap_colz, vmin=1e-3, vmax=vmax
        )
        axes[2, b].set_title(f"DATA (Ex {b})", fontsize=10)
        plt.colorbar(im2, ax=axes[2, b], fraction=0.046, pad=0.04)

    axes[0, 0].set_ylabel("y [pix]")
    axes[1, 0].set_ylabel("y [pix]")
    axes[2, 0].set_ylabel("y [pix]")

    plt.subplots_adjust(hspace=0.52, wspace=0.35)
    os.makedirs(plotdir, exist_ok=True)
    out_path = os.path.join(plotdir, "clusters10_test.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")

    val_dir = "plot/validation_plots"
    if os.path.abspath(plotdir) != os.path.abspath(val_dir):
        os.makedirs(val_dir, exist_ok=True)
        plt.savefig(
            os.path.join(val_dir, "clusters10_test.png"),
            dpi=150,
            bbox_inches="tight",
        )

    plt.close(fig)
    print(f"Salvato confronto 10 cluster in: {out_path}")


# =====================================================================
# 6. ENTRY POINTS (forward_test, train_model, test_training)
# =====================================================================

def forward_test(
    dataset, loader=None, device=None, batch_size=32, n_clusters=32, **kwargs
):
    dataset, loader, device, _ = _resolve_dataset_and_loader(
        dataset,
        loader,
        device=device,
        batch_size=batch_size,
        n_clusters=n_clusters,
        is_test=False,
    )
    model = build_model_from_dataset(dataset, device=device, loader=loader)
    print(f"Initialized LocalDetectorTransportModel (v3.2) on device {device}")

    batch = next(iter(loader))
    sim_images = F.relu(batch["sim_images"]).to(device)
    data_images = F.relu(batch["data_images"]).to(device)
    sim_cond = batch["sim_cond"].to(device)
    data_cond = batch["data_cond"].to(device)
    sim_scalars = batch["sim_scalars"].to(device)

    B, N, H, W = sim_images.shape
    s_img = sim_images.reshape(B * N, 1, H, W)
    d_img = data_images.reshape(B * N, 1, H, W)
    s_cond = (
        sim_cond.reshape(B * N, -1)
        if sim_cond.ndim == 3
        else sim_cond.repeat_interleave(N, dim=0)
    )
    d_cond = (
        data_cond.reshape(B * N, -1)
        if data_cond.ndim == 3
        else data_cond.repeat_interleave(N, dim=0)
    )
    s_scal = sim_scalars.reshape(B * N, -1)
    s_pos = batch["sim_pos"].reshape(B * N, 2).to(device) if "sim_pos" in batch else None
    d_pos = batch["data_pos"].reshape(B * N, 2).to(device) if "data_pos" in batch else None

    out = model(s_img, s_cond, d_cond, s_scal, compute_identity=True, sim_pos=s_pos)
    loss_weights = get_loss_weights(0, 50)
    loss, info = compute_cygno_loss(
        pred=out["pred_images"],
        delta_h=out["delta_h"],
        loss_weights=loss_weights,
        pred_identity=out["pred_identity"],
        sim_images=s_img,
        data_images=d_img,
        batch_shape=(B, N),
        sim_pos=s_pos,
        data_pos=d_pos,
    )
    loss.backward()

    grad_norm_mean = model.mean_net[-1].weight.grad.norm().item()
    grad_norm_std = model.std_net[-1].weight.grad.norm().item()
    print("Predicted images shape:", tuple(out["pred_images"].shape))
    print("Mean gain at init:", f"{out['gain'].mean().item():.4f}")
    print("Grad norm mean_net:", f"{grad_norm_mean:.4e} | std_net: {grad_norm_std:.4e}")
    print("Init loss breakdown:", {k: round(v, 4) for k, v in info.items()})


def train_model(
    dataset,
    loader=None,
    checkpoint=None,
    device=None,
    epochs=50,
    lr=1e-3,
    outputfile="best_model.pt",
    plot_losses=True,
    plotdir="plots",
    batch_size=32,
    n_clusters=32,
    max_batches=80,
    val_fraction=0.15,
    val_max_items=256,
    min_clusters_per_condition=200,
    split_seed=12345,
    radial_bins=(0, 300, 500, 650, 800, 2000),
    model_version="v4.7",
    **kwargs,
):
    """
    val_fraction: frazione di cluster per chiave tenuta fuori dal training
        (split deterministico, vedi ConditionalClusterDataset). 0 = nessun
        validation set: il best viene scelto sulla loss di training (vecchio
        comportamento).
    val_max_items: numero massimo di combinazioni (sim, data) valutate a ogni epoca.
    min_clusters_per_condition: chiavi SIM/DATA con meno cluster sono escluse.
    radial_bins: anelli di distanza dal centro dell'immagine [px]; ogni elemento
        del batch prende SIM e DATA dallo stesso anello (None = nessun vincolo).
    model_version: "v4" (PhysicsTransportModel) o "v3" (vecchio modello).
        Ripartendo da un checkpoint vale la versione del checkpoint.
    """
    if "outputmodel" in kwargs and kwargs["outputmodel"] is not None:
        outputfile = kwargs["outputmodel"]

    # Compatibilità nel caso venga passato `device` come 3° argomento posizionale
    if isinstance(checkpoint, str) and checkpoint.startswith(("cpu", "mps", "cuda")):
        device = checkpoint
        checkpoint = None

    # Compatibilita': train_model(inputfile, outputmodel, ...) posizionale
    if isinstance(dataset, str) and isinstance(loader, str):
        if loader.startswith(("cpu", "mps", "cuda")):
            device = loader
        else:
            outputfile = loader
        loader = None

    val_loader = None
    if isinstance(dataset, str):
        print(f"Caricamento dataset da {dataset} ...")
        with open(dataset, "rb") as f:
            bundle = pickle.load(f)
        use_val = val_fraction is not None and val_fraction > 0
        split_kw = dict(
            val_fraction=val_fraction if use_val else 0.0,
            split_seed=split_seed,
            min_clusters_per_condition=min_clusters_per_condition,
            radial_bins=list(radial_bins) if radial_bins is not None else None,
        )
        dataset, loader = build_dataloader(
            bundle,
            batch_size=batch_size,
            n_clusters=n_clusters,
            shuffle=True,
            is_test=False,
            split="train" if use_val else "all",
            **split_kw,
        )
        if use_val:
            _, val_loader = build_dataloader(
                bundle,
                batch_size=batch_size,
                n_clusters=n_clusters,
                shuffle=False,
                is_test=True,
                split="val",
                max_test_items=val_max_items,
                **split_kw,
            )
            print(f"Validation set: {len(val_loader.dataset)} combinazioni (sim, data) fisse")
        del bundle
        device = _resolve_device(device)
    else:
        dataset, loader, device, outputfile = _resolve_dataset_and_loader(
            dataset,
            loader,
            device=device,
            file_arg=outputfile,
            batch_size=batch_size,
            n_clusters=n_clusters,
            is_test=False,
        )
    if val_loader is None:
        print("ATTENZIONE: nessun validation set, il best model e' scelto sulla loss di training.")

    print(f"=== TRAIN THE MODEL on {device} ===")
    os.makedirs(os.path.dirname(os.path.abspath(outputfile)), exist_ok=True)

    best_path = (
        outputfile.replace("last", "best")
        if "last" in os.path.basename(outputfile)
        else outputfile
    )
    last_path = (
        outputfile.replace("best", "last")
        if "best" in os.path.basename(outputfile)
        else outputfile.replace(".pt", "_last.pt")
    )

    ckpt = None
    if checkpoint is not None and os.path.exists(checkpoint):
        ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
        ck_version = checkpoint_model_version(ckpt)
        if ck_version != model_version:
            print(f"Checkpoint di versione {ck_version}: uso quella al posto di {model_version}")
            model_version = ck_version

    model = build_model_from_dataset(
        dataset, device=device, loader=loader, model_version=model_version
    )
    print(f"Modello: {type(model).__name__} ({model_version})")
    # I parametri fisici globali (scalari: b_sim, rumore, alone) hanno un solo
    # grado di liberta' ciascuno: learning rate 10x, altrimenti le reti per
    # condizione (saturazione, guadagno) si adattano prima e li sostituiscono.
    scalar_params = [p for n, p in model.named_parameters() if p.ndim == 0 and p.requires_grad]
    other_params = [p for n, p in model.named_parameters() if p.ndim > 0 and p.requires_grad]
    optimizer = torch.optim.Adam(
        [{"params": other_params, "lr": lr},
         {"params": scalar_params, "lr": 10.0 * lr}]
    )

    start_epoch = 0
    if ckpt is not None:
        model.load_state_dict(_extract_state_dict(ckpt))
        if isinstance(ckpt, dict) and "optimizer_state_dict" in ckpt:
            try:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            except ValueError:
                # checkpoint con un solo gruppo di parametri (versioni precedenti)
                print("Stato dell'optimizer non compatibile: riparto con Adam nuovo")
        if isinstance(ckpt, dict) and "epoch" in ckpt:
            start_epoch = ckpt["epoch"] + 1
        print(f"Ripreso training dall'epoca {start_epoch}")

    best_val_loss = float("inf")
    # Ripresa: recupera la loss del best gia' salvato, altrimenti la prima
    # epoca dopo la ripresa lo sovrascriverebbe anche se peggiore.
    # Si recupera solo se e' della stessa metrica (val vs train).
    metric_name = "val" if val_loader is not None else "train"
    if checkpoint is not None and os.path.exists(best_path):
        try:
            prev_best = torch.load(best_path, map_location="cpu", weights_only=False)
            prev_metric = prev_best.get("loss_metric", "train") if isinstance(prev_best, dict) else None
            prev_version = checkpoint_model_version(prev_best)
            if prev_version != model_version:
                prev_metric = f"{prev_metric} ({prev_version})"
            if prev_metric == metric_name and "loss" in prev_best:
                best_val_loss = float(prev_best["loss"])
                print(f"Best precedente ({metric_name}) in {best_path}: loss = {best_val_loss:.4f}")
            else:
                print(
                    f"Best precedente in {best_path} usa la metrica '{prev_metric}', "
                    f"ora '{metric_name}': non confrontabile, riparto da inf."
                )
        except Exception as e:
            print(f"Impossibile leggere {best_path} ({e}), riparto da inf.")
    history = defaultdict(list)

    for epoch in range(start_epoch, epochs):
        print(f"\t|Start epoch n. {epoch}...", flush=True)
        loss_weights = get_loss_weights(epoch, epochs)

        stats = train_epoch(
            model,
            loader,
            optimizer,
            loss_weights,
            device,
            max_batches=max_batches,
        )

        print(f"epoch {epoch}", flush=True)
        for k, v in stats.items():
            print(f"{k}: {v:.4f}", flush=True)
            history[k].append(v)

        if hasattr(model, "optics_deltas"):
            # Delta ottiche apprese lungo il raggio (z = 25 cm), per seguire la convergenza
            with torch.no_grad():
                rr = torch.tensor([150.0, 450.0, 600.0, 750.0, 900.0], device=device)
                pos = torch.stack([rr + IMAGE_CENTER[0], torch.full_like(rr, IMAGE_CENTER[1])], -1)
                dd = model.optics_deltas(pos, torch.full_like(rr, 25.0)).cpu().numpy()
            print(
                "ottica z=25, r=150/450/600/750/900 px: "
                f"Δ_rad {np.round(dd[:, 0], 2).tolist()}  Δ_tan {np.round(dd[:, 1], 2).tolist()}",
                flush=True,
            )
        if hasattr(model, "condition_summary"):
            for zr in (5.0, 25.0, 46.5):
                print("  " + model.condition_summary(
                    (zr, 0.0214, 1450.0), (zr, 0.902, 21.4, 1.3)), flush=True)

        if val_loader is not None:
            val_stats = evaluate_epoch(model, val_loader, loss_weights, device)
            print(
                "val: " + ", ".join(f"{k}={v:.4f}" for k, v in val_stats.items()),
                flush=True,
            )
            for k, v in val_stats.items():
                history[f"val_{k}"].append(v)
            monitor = val_stats["total"]
        else:
            monitor = stats["total"]

        if np.isfinite(monitor) and monitor < best_val_loss:
            best_val_loss = monitor
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "loss": best_val_loss,
                    "loss_metric": metric_name,
                    "model_version": model_version,
                },
                best_path,
            )
            print(
                f"Nuovo miglior modello salvato all'epoca {epoch} in {best_path} (loss = {best_val_loss:.4f})",
                flush=True,
            )

    # Salva l'ultima epoca in last_path senza sovrascrivere best_path
    torch.save(
        {
            "epoch": epochs - 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "model_version": model_version,
        },
        last_path,
    )

    if plot_losses:
        plot_training_history(history, output_dir=plotdir)

    # Ricarica il miglior modello salvato per il plot finale e il return
    if os.path.exists(best_path):
        best_ckpt = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(_extract_state_dict(best_ckpt))

    plot_10_clusters_comparison(
        model=model,
        dataset=dataset,
        device=device,
        plotdir=plotdir,
        n_clusters=n_clusters,
        fallback_loader=loader,
        shuffle=True,
    )

    return model, dict(history)


def test_training(
    dataset,
    loader=None,
    device=None,
    model_file="best_model.pt",
    plotdir="plots",
    batch_size=32,
    n_clusters=32,
    **kwargs,
):
    if "modelfile" in kwargs and kwargs["modelfile"] is not None:
        model_file = kwargs["modelfile"]

    # Caso 1: test_training(model, inputfile_or_dataset)
    if isinstance(dataset, nn.Module):
        model = dataset
        device = next(model.parameters()).device
        plot_10_clusters_comparison(
            model=model,
            dataset=loader,
            device=device,
            plotdir=plotdir,
            n_clusters=n_clusters,
            shuffle=True,
        )
        return model

    # Caso 2: test_training(model_file.pt, inputfile_or_dataset, device=...)
    if isinstance(dataset, str) and dataset.endswith(".pt"):
        model_file = dataset
        target_data = loader
        device = _resolve_device(device)
        if isinstance(target_data, str):
            ds_obj, test_loader = build_dataloader(
                target_data,
                batch_size=batch_size,
                n_clusters=n_clusters,
                shuffle=True,
                is_test=True,
                num_workers=0,
            )
        else:
            ds_obj = target_data
            test_loader = None

        print(f"Loading model from: {model_file}")
        ckpt = torch.load(model_file, map_location=device, weights_only=False)
        model = build_model_from_dataset(
            ds_obj, device=device, loader=test_loader,
            model_version=checkpoint_model_version(ckpt),
        )
        model.load_state_dict(_extract_state_dict(ckpt))

        plot_10_clusters_comparison(
            model=model,
            dataset=ds_obj,
            device=device,
            plotdir=plotdir,
            n_clusters=n_clusters,
            fallback_loader=test_loader,
            shuffle=True,
        )
        return model

    # Caso 3: test_training(inputfile, model_file) o test_training(ds_obj, loader, model_file=...)
    dataset, loader, device, model_file = _resolve_dataset_and_loader(
        dataset,
        loader,
        device=device,
        file_arg=model_file,
        batch_size=batch_size,
        n_clusters=n_clusters,
        is_test=True,
    )

    print(f"Loading model from: {model_file}")
    ckpt = torch.load(model_file, map_location=device, weights_only=False)
    model = build_model_from_dataset(
        dataset, device=device, loader=loader,
        model_version=checkpoint_model_version(ckpt),
    )
    model.load_state_dict(_extract_state_dict(ckpt))

    plot_10_clusters_comparison(
        model=model,
        dataset=dataset,
        device=device,
        plotdir=plotdir,
        n_clusters=n_clusters,
        fallback_loader=loader,
        shuffle=True,
    )
    return model