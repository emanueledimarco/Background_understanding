"""
Applicazione della correzione SIM -> DATI a cluster di dimensione qualsiasi.

Il training usa francobolli 64x64 (Cluster.to_image(64)), ma tutti gli operatori
del PhysicsTransportModel (convoluzioni, affine_grid, gate del footprint) non
dipendono dalla dimensione dell'immagine. Per i cluster grandi (tracce lunghe,
alfa, rinculi da AmBe) il 64x64 taglia luce e altera la correzione vicino ai
bordi (alone/diffusione senza vicini): i toy MC davano -20..-26% sulla luce di
bordo e -3..-4% sull'integrale. Qui ogni cluster e' messo su una tela adattiva
= riquadro del cluster + margine, arrotondata a un multiplo di 16 px.

Uso tipico:

    from training.apply_correction import load_transport_model, correct_clusters
    model = load_transport_model("results/v47_run1/best_model.pt")
    corr = correct_clusters(model, clusters, sim_cond=(z, alpha, lam),
                            data_cond=(z, P, T, H))
    # corr[i] = array [n, 3] (x, y, q) relativo al centroide, come c.pix

Le immagini SIM vanno passate GREZZE (pixel <= 0 del pedestal inclusi): v4.7
usa i pixel <= 0 per stimare il rumore; le versioni precedenti rettificano da sole.
"""
import numpy as np
import torch
import torch.nn.functional as F

from training.clusterTraining import (
    IMAGE_CENTER,
    PhysicsTransportModel,
    checkpoint_model_version,
    _extract_state_dict,
)


def _cluster_position(c):
    """(xmean, ymean) del cluster nel sistema dei DATI; centro immagine se assente.
    Copia di data_reading.read_data_2D._cluster_position, che importa ROOT:
    ROOT e torch nello stesso processo possono andare in segfault."""
    x, y = getattr(c, "xmean", None), getattr(c, "ymean", None)
    if x is None or y is None or not np.isfinite(x) or not np.isfinite(y):
        return IMAGE_CENTER
    return (float(x), float(y))


def load_transport_model(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    version = checkpoint_model_version(ck)
    model = PhysicsTransportModel(version=version)
    model.load_state_dict(_extract_state_dict(ck))
    model.model_version = version
    return model.to(device).eval()


def canvas_size(c, margin=24, min_size=64, multiple=16):
    """Lato della tela quadrata che contiene il cluster (centrato) + margine."""
    half = np.abs(np.round(c.pix[:, :2])).max() if len(c.pix) else 0
    size = int(2 * (half + margin) + 1)
    size = max(min_size, size)
    return int(np.ceil(size / multiple) * multiple)


def cluster_image(c, size):
    """Come Cluster.to_image ma con lato arbitrario (nessun taglio se size e' grande)."""
    img = np.zeros((size, size), dtype=np.float32)
    ctr = size // 2
    x = np.round(c.pix[:, 0]).astype(int) + ctr
    y = np.round(c.pix[:, 1]).astype(int) + ctr
    ok = (x >= 0) & (x < size) & (y >= 0) & (y < size)
    np.add.at(img, (y[ok], x[ok]), c.pix[ok, 2])
    return img


def image_to_pix(img):
    """Pixel non nulli dell'immagine -> array [n, 3] (x, y, q) relativo al centro."""
    ctr = img.shape[0] // 2
    y, x = np.nonzero(img)
    return np.stack([x - ctr, y - ctr, img[y, x]], axis=1).astype(np.float32)


@torch.no_grad()
def correct_clusters(model, clusters, sim_cond, data_cond, margin=24, min_size=64,
                     batch_size=64, seed=None, device="cpu"):
    """
    Corregge una lista di cluster SIM verso le condizioni dei dati.

    sim_cond: (z, alpha, lambda) oppure array [N, 3] per cluster.
    data_cond: (z, P, T, H) oppure array [N, 4] per cluster.
    I cluster sono raggruppati per lato della tela, cosi' i batch hanno immagini
    della stessa dimensione. Ritorna una lista di array [n, 3] (x, y, q).
    """
    if seed is not None:
        torch.manual_seed(seed)
    n = len(clusters)
    sc = np.broadcast_to(np.asarray(sim_cond, dtype=np.float32), (n, 3))
    dc = np.broadcast_to(np.asarray(data_cond, dtype=np.float32), (n, 4))
    sizes = np.array([canvas_size(c, margin, min_size) for c in clusters])
    out = [None] * n
    for s in np.unique(sizes):
        idx = np.nonzero(sizes == s)[0]
        for k in range(0, len(idx), batch_size):
            ii = idx[k:k + batch_size]
            imgs = torch.as_tensor(
                np.stack([cluster_image(clusters[i], int(s)) for i in ii]), device=device
            ).unsqueeze(1)
            pos = torch.tensor([_cluster_position(clusters[i]) for i in ii],
                               dtype=torch.float32, device=device)
            res = model(imgs, torch.as_tensor(sc[ii].copy(), device=device),
                        torch.as_tensor(dc[ii].copy(), device=device), None,
                        sim_pos=pos)
            pred = F.relu(res["pred_images"])[:, 0].cpu().numpy()
            for j, i in enumerate(ii):
                out[i] = image_to_pix(pred[j])
    return out
