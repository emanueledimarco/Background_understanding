"""
Toy MC di cluster "tipo SIM" per testare la correzione v4.6 su strutture
assenti dal training: tracce lunghe (oltre la finestra 64x64), profili tipo
picco di Bragg, depositi molto densi.

Modello del toy (calibrato sui cluster SIM di 55Fe, vedi calibrate()):
  - traccia = segmento (o spezzata) con dE/dx(s) lungo l'ascissa curvilinea s
  - diffusione trasversa gaussiana isotropa: sigma^2 = SIG0_2 + D2 * z [px^2]
  - segnale atteso S (fotoni per pixel), luce totale = E * LY
  - pixel osservati: S + N(0, sqrt(VAR_K * S + PED^2))
  - footprint "ricostruito": pixel con S liscio > T_FP (piu' i loro vicini),
    i pixel fuori sono 0 come nei cluster SIM (rumore incluso, anche <= 0)
"""
import numpy as np
from scipy import ndimage

PED = 3.6        # rumore di pedestal [conteggi] (dai pixel negativi della SIM)
VAR_K = 3.4      # Var(N|S) = VAR_K * S (misurato su dati e SIM)
D2 = 0.73        # px^2/cm per asse (pendenza della SIM)
SIG0_2 = 16.0    # px^2: parte indipendente da z (+ range del fotoelettrone 55Fe)
T_FP = 1.5       # soglia del footprint sul segnale atteso [conteggi] (calibrata sui 55Fe SIM)
DILATE = 5       # dilatazione del footprint [px] (calibrata: npix e frazione <= 0 della SIM)


def render(points, weights, sigma2, size, rng=None, noise=True, center=None):
    """
    points: [M, 2] posizioni (px, origine = centro della tela) dei depositi
    weights: [M] luce di ciascun deposito; sigma2: varianza di diffusione [px^2]
    Ritorna (immagine osservata con footprint, segnale atteso S).
    """
    rng = np.random.default_rng() if rng is None else rng
    c = size // 2 if center is None else center
    S = np.zeros((size, size))
    x = points[:, 0] + c
    y = points[:, 1] + c
    # deposito bilineare su griglia fine, poi diffusione
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - x0, y - y0
    for dx, dy, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)),
                      (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        xi, yi = x0 + dx, y0 + dy
        ok = (xi >= 0) & (xi < size) & (yi >= 0) & (yi < size)
        np.add.at(S, (yi[ok], xi[ok]), (weights * w)[ok])
    S = ndimage.gaussian_filter(S, np.sqrt(sigma2))
    fp = ndimage.binary_dilation(S > T_FP, iterations=DILATE)
    if not noise:
        return S * fp, S
    obs = S + rng.normal(0.0, 1.0, S.shape) * np.sqrt(VAR_K * S + PED ** 2)
    return np.where(fp, obs, 0.0), S


def track_points(length, dedx="flat", step=0.25, angle=0.0, curvature=0.0,
                 bragg_ratio=4.0):
    """
    Punti lungo una traccia di `length` px, centrata nell'origine.
    dedx: "flat" (MIP), "bragg" (dE/dx cresce fino al picco alla fine),
          "bragg_cut" come bragg ma gia' tagliata (solo la parte finale)
    curvature: deflessione angolare totale [rad] (traccia ad arco)
    Ritorna (punti [M,2], dE/dx relativo [M]) con sum = 1.
    """
    s = np.arange(0.0, length + 1e-9, step)
    if dedx == "flat":
        w = np.ones_like(s)
    else:
        # Bethe ~ (R - s)^-0.45 vicino alla fine, arrotondato dalla diffusione:
        R = length + 1.5
        w = (R - s) ** -0.45
        # normalizza: rapporto picco / inizio traccia = bragg_ratio
        w = 1.0 + (bragg_ratio - 1.0) * (w - w[0]) / (w.max() - w[0])
    w = w / w.sum()
    th = angle + curvature * (s / max(length, 1e-6) - 0.5)
    dx = np.cos(th) * step
    dy = np.sin(th) * step
    pts = np.stack([np.cumsum(dx), np.cumsum(dy)], -1)
    pts -= np.average(pts, axis=0, weights=w)
    return pts, w


def make_cluster(kind, z, total_light, size=64, rng=None, **kw):
    """Genera un cluster toy. kind: 'spot', 'track'. Ritorna (obs, S)."""
    sigma2 = SIG0_2 + D2 * z
    if kind == "spot":
        pts, w = np.zeros((1, 2)), np.ones(1)
    else:
        pts, w = track_points(**kw)
    return render(pts, w * total_light, sigma2, size, rng=rng)


def calibrate(target_npix, target_fneg, z, light, rng=None):
    """Sceglie T_FP cosi' che lo spot toy abbia npix e frazione <= 0 della SIM."""
    global T_FP
    best = None
    for t in np.linspace(0.5, 6.0, 23):
        T_FP = t
        n, f = [], []
        for _ in range(40):
            obs, _ = make_cluster("spot", z, light, rng=rng)
            m = obs != 0
            n.append(m.sum())
            f.append((obs[m] <= 0).mean())
        d = abs(np.median(n) / target_npix - 1) + abs(np.median(f) - target_fneg)
        if best is None or d < best[0]:
            best = (d, t, np.median(n), np.median(f))
    T_FP = best[1]
    return best
