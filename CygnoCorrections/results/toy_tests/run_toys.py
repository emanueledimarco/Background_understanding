"""Applica la correzione v4.6 a cluster toy e misura cosa cambia."""
import sys, json, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "."); sys.path.insert(0, "results/toy_tests")
import toys
from training.clusterTraining import PhysicsTransportModel, checkpoint_model_version, _extract_state_dict

MODEL = sys.argv[1] if len(sys.argv) > 1 else "results/v46_run1/best_model.pt"
SIZE, NREP, R_POS = 256, 24, 300.0
SIM_KEY = (0.0214, 1450.0); DATA_KEY = (0.909, 21.4, 1.5)

ck = torch.load(MODEL, map_location="cpu", weights_only=False)
model = PhysicsTransportModel(version=checkpoint_model_version(ck))
model.load_state_dict(_extract_state_dict(ck)); model.eval()

CASES = [
    ("Fe55 z=5",          dict(kind="spot", z=5.0,  total_light=7300.0)),
    ("Fe55 z=25",         dict(kind="spot", z=25.0, total_light=11000.0)),
    ("Fe55 z=46.5",       dict(kind="spot", z=46.5, total_light=11500.0)),
    ("MIP L=40",          dict(kind="track", z=25.0, length=40,  dedx="flat", per_px=60.0, angle=0.4)),
    ("MIP L=100",         dict(kind="track", z=25.0, length=100, dedx="flat", per_px=60.0, angle=0.4)),
    ("MIP L=200",         dict(kind="track", z=25.0, length=200, dedx="flat", per_px=60.0, angle=0.4)),
    ("Bragg L=30",        dict(kind="track", z=25.0, length=30,  dedx="bragg", per_px=300.0, angle=-0.7)),
    ("Bragg L=120",       dict(kind="track", z=25.0, length=120, dedx="bragg", per_px=300.0, angle=-0.7)),
    ("Bragg L=120 x5",    dict(kind="track", z=25.0, length=120, dedx="bragg", per_px=1500.0, angle=-0.7)),
    ("denso L=6 (NR)",    dict(kind="track", z=25.0, length=6,   dedx="bragg", per_px=5000.0, angle=1.0)),
    ("curva L=80",        dict(kind="track", z=25.0, length=80,  dedx="flat", per_px=150.0, angle=0.0, curvature=2.0)),
]

def gen(case, rng, size=SIZE):
    c = dict(case); kind = c.pop("kind"); z = c.pop("z")
    if kind == "spot":
        return toys.make_cluster("spot", z, c["total_light"], size=size, rng=rng), z
    per_px = c.pop("per_px")
    return toys.make_cluster("track", z, per_px * c["length"], size=size, rng=rng, **c), z

def correct(imgs, z):
    B = imgs.shape[0]
    x = torch.as_tensor(imgs, dtype=torch.float32).unsqueeze(1)
    sc = torch.tensor([[z, *SIM_KEY]] * B); dc = torch.tensor([[z, *DATA_KEY]] * B)
    pos = torch.tensor([[1152.0 + R_POS, 1152.0]] * B)
    with torch.no_grad():
        out = model(x, sc, dc, torch.zeros(B, 1), sim_pos=pos)  # SIM grezza: v4.7 usa i pixel <= 0; le versioni precedenti rettificano da sole
    return F.relu(out["pred_images"])[:, 0].numpy()

def axis_stats(img, axis=None):
    """Momenti sull'asse principale (o su quello dato) e profilo proiettato, pesi = carica > 1.5."""
    H, W = img.shape; yy, xx = np.mgrid[0:H, 0:W]
    w = np.where(img > 1.5, img, 0.0); I = w.sum()
    xm, ym = (w * xx).sum() / I, (w * yy).sum() / I
    cxx = (w * (xx - xm) ** 2).sum() / I; cyy = (w * (yy - ym) ** 2).sum() / I; cxy = (w * (xx - xm) * (yy - ym)).sum() / I
    if axis is None:
        ev, V = np.linalg.eigh([[cxx, cxy], [cxy, cyy]]); axis = V[:, 1]
    u = (xx - xm) * axis[0] + (yy - ym) * axis[1]; v = -(xx - xm) * axis[1] + (yy - ym) * axis[0]
    lam_u = (w * u * u).sum() / I; lam_v = (w * v * v).sum() / I
    o = np.argsort(u.ravel()); cw = np.cumsum(w.ravel()[o]) / I
    q02, q98 = np.interp([0.02, 0.98], cw, u.ravel()[o])
    return dict(I=float(img[img > 0].sum()), rms_len=float(np.sqrt(lam_u)), rms_wid=float(np.sqrt(lam_v)),
                ext=float(q98 - q02), axis=axis, u=u, w=w, xm=xm, ym=ym)

def profile(st, edges):
    h, _ = np.histogram(st["u"].ravel(), edges, weights=st["w"].ravel()); return h / st["w"].sum()

rng = np.random.default_rng(7)
results, store = {}, {}
for name, case in CASES:
    sims, z = [], None
    for _ in range(NREP):
        (obs, S), z = gen(case, rng); sims.append(obs)
    sims = np.stack(sims); cors = correct(sims, z)
    rows = []
    for s, c in zip(sims, cors):
        a = axis_stats(np.clip(s, 0, None)); b = axis_stats(c, axis=a["axis"])
        rows.append((b["I"] / a["I"], b["rms_len"] - a["rms_len"], b["rms_wid"] - a["rms_wid"], b["ext"] - a["ext"],
                     a["rms_len"], a["rms_wid"], a["ext"], b["rms_wid"] ** 2 - a["rms_wid"] ** 2))
    r = np.array(rows)
    results[name] = dict(z=z, I_ratio=r[:, 0].mean(), d_len=r[:, 1].mean(), d_wid=r[:, 2].mean(), d_ext=r[:, 3].mean(),
                         len0=r[:, 4].mean(), wid0=r[:, 5].mean(), ext0=r[:, 6].mean(), d_wid2=r[:, 7].mean(),
                         d_ext_sd=r[:, 3].std())
    store[name] = (sims[0], cors[0], sims, cors)
    print(f"{name:16s} z={z:4.1f}  I corr/sim {results[name]['I_ratio']:.3f}  "
          f"rms len {results[name]['len0']:6.2f} {results[name]['d_len']:+5.2f}  "
          f"rms wid {results[name]['wid0']:5.2f} {results[name]['d_wid']:+5.2f} (Δσ² {results[name]['d_wid2']:+5.1f} px²)  "
          f"estensione 2-98% {results[name]['ext0']:6.1f} {results[name]['d_ext']:+5.2f} ± {results[name]['d_ext_sd']:.2f} px", flush=True)
np.save("results/toy_tests/store.npy", {k: (v[0], v[1]) for k, v in store.items()}, allow_pickle=True)
TAG = checkpoint_model_version(ck).replace(".", "")
json.dump(results, open(f"results/toy_tests/results_{TAG}.json", "w"), indent=1, default=float)
import pickle; pickle.dump(store, open(f"results/toy_tests/toy_store_{TAG}.pkl", "wb"))
