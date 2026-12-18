#!/usr/bin/env python
"""
Applica la correzione SIM -> DATI a un file ROOT ricostruito di simulazione e
scrive un friend tree allineato evento per evento e cluster per cluster.

I cluster sono letti con la stessa classe e la stessa funzione del training
(data_reading.cluster.build_clusters_from_event), quindi centratura, pixel
grezzi (pedestal <= 0 compresi) e scambio x<->y sono identici al training.
La correzione usa training.apply_correction.correct_clusters: tela adattiva,
nessun taglio a 64x64 per le tracce lunghe.

Uso (da CygnoCorrections, dopo source ~/cernbox/scripts/cygno_env_py315.sh):

  python -m application.correct_tree reco_LIMEQFpo218_CATODO_3D.root \
      --model results/v47_run1/best_model.pt \
      --sim-cond 50 0.0209 1350 --data-cond 0.910 21.3 1.35 \
      --min-integral 1e4 -o reco_LIMEQFpo218_CATODO_3D_corr.root

  # nel friend (tree "Friend", una entry per evento, vettori lunghi nSc):
  #   redpix_ix_corr, redpix_iy_corr, redpix_iz_corr, sc_redpixIdx_corr   pixel corretti
  #   sc_corrected   1 = corretto, 0 = copiato senza correzione, -1 = nessun pixel salvato
  #   sc_<var>_sim / sc_<var>_corr   momenti calcolati con LA STESSA funzione su SIM e CORR

  # in ROOT:  Events->AddFriend("Friend", "..._corr.root")

La z della chiave e' una per cluster. Con --sim-cond si usa la stessa z per tutti;
con --z-branch NOME la z si legge dal tree (MC truth): un valore per evento oppure
un vettore lungo nSc, uno per cluster. Le tracce inclinate (alfa dal catodo) hanno
z variabile lungo la traccia: si usa la z rappresentativa (es. quella del punto di
emissione). Il training copre z <= 46.5 cm: oltre e' un'estrapolazione.

API:
  from application.correct_tree import read_clusters, cluster_moments, correct_file
"""
import torch  # PRIMA di scipy/ROOT: l'ordine inverso puo' dare segfault (OpenMP)

import argparse
import json
import os
import time

import awkward as ak
import numpy as np
import uproot
import yaml

from data_reading.cluster import build_clusters_from_event, swap_cluster_xy
from training.apply_correction import correct_clusters, load_transport_model

BASE_BRANCHES = ["nSc", "sc_redpixIdx", "redpix_ix", "redpix_iy", "redpix_iz", "sc_xmean", "sc_ymean"]
MOMENT_VARS = ["integral", "nhits", "xmean", "ymean", "longrms", "latrms", "extent"]


def default_scalar_vars():
    with open("cluster_training_list.json") as f:
        return json.load(f)["all_cluster_variables"]


def default_swap_xy():
    """sim_swap_xy dal flow_configuration.yaml (la SIM e' trasposta rispetto ai dati)."""
    try:
        with open("flow_configuration.yaml") as f:
            return bool(yaml.safe_load(f)["data_inputs"].get("sim_swap_xy", False))
    except (OSError, KeyError, TypeError):
        return False


def read_clusters(arrays, iev, scalar_vars, cond=(), swap_xy=False):
    """
    Cluster dell'evento iev, come nel training, con meta["cluster_idx"] = indice in sc_*.
    I cluster senza pixel salvati (sc_redpixIdx = -1) non compaiono.
    swap_xy=True porta i pixel e il centroide nel sistema dei DATI.
    """
    clusters = build_clusters_from_event(arrays, iev, scalar_vars=scalar_vars, conditions=cond)
    if swap_xy:
        for c in clusters:
            swap_cluster_xy(c)
    return clusters


def cluster_moments(pix, x0=0.0, y0=0.0, thr=1.5):
    """
    Momenti di un cluster da pixel [n, 3] (x, y, q) relativi a (x0, y0).
    integral = somma di q (tutti i pixel, come sc_integral); nhits = pixel con q > thr;
    centroide, rms longitudinale/trasverso e estensione 2-98% lungo l'asse
    principale con pesi q > thr. Va usata sia su SIM sia su CORR (e sui dati).
    """
    out = dict.fromkeys(MOMENT_VARS, np.nan)
    if len(pix) == 0:
        return out
    x, y, q = pix[:, 0], pix[:, 1], pix[:, 2]
    out["integral"] = float(q.sum())
    w = np.where(q > thr, q, 0.0)
    out["nhits"] = int((q > thr).sum())
    W = w.sum()
    if out["nhits"] < 3 or W <= 0:
        return out
    xm, ym = (w * x).sum() / W, (w * y).sum() / W
    dx, dy = x - xm, y - ym
    cov = np.array([[(w * dx * dx).sum(), (w * dx * dy).sum()], [(w * dx * dy).sum(), (w * dy * dy).sum()]]) / W
    ev, V = np.linalg.eigh(cov)
    a = V[:, 1]
    u = dx * a[0] + dy * a[1]
    o = np.argsort(u)
    cw = np.cumsum(w[o]) / W
    q02, q98 = np.interp([0.02, 0.98], cw, u[o])
    out.update(xmean=float(xm + x0), ymean=float(ym + y0), longrms=float(np.sqrt(max(ev[1], 0))),
               latrms=float(np.sqrt(max(ev[0], 0))), extent=float(q98 - q02))
    return out


def _event_output(nsc, clusters, corrected, swap_back):
    """Vettori del friend per un evento (lunghi nSc) e pixel concatenati in coordinate globali."""
    ix, iy, iz, idx = [], [], [], np.full(nsc, -1, np.int64)
    flag = np.full(nsc, -1, np.int32)
    mom = {f"sc_{v}_{t}": np.full(nsc, np.nan) for v in MOMENT_VARS for t in ("sim", "corr")}
    n = 0
    for c, (pc, done) in zip(clusters, corrected):
        isc = c.meta["cluster_idx"]
        x0, y0 = c.xmean, c.ymean
        for tag, p in (("sim", c.pix), ("corr", pc)):
            m = cluster_moments(p, x0, y0)
            for v in MOMENT_VARS:
                mom[f"sc_{v}_{tag}"][isc] = m[v]
        gx, gy = pc[:, 0] + x0, pc[:, 1] + y0
        if swap_back:   # torna al sistema della SIM, coerente con il tree originale
            gx, gy = gy, gx
            for tag in ("sim", "corr"):
                mom[f"sc_xmean_{tag}"][isc], mom[f"sc_ymean_{tag}"][isc] = mom[f"sc_ymean_{tag}"][isc], mom[f"sc_xmean_{tag}"][isc]
        idx[isc] = n
        flag[isc] = 1 if done else 0
        n += len(pc)
        ix.append(gx); iy.append(gy); iz.append(pc[:, 2])
    cat = (lambda L: np.concatenate(L).astype(np.float32) if L else np.zeros(0, np.float32))
    return dict(redpix_ix_corr=cat(ix), redpix_iy_corr=cat(iy), redpix_iz_corr=cat(iz),
                sc_redpixIdx_corr=idx, sc_corrected=flag, **mom)


def _cluster_z(arrays, iev, clusters, z_branch, z_default):
    """z per cluster: dal branch z_branch (per evento o per cluster) oppure z_default."""
    if z_branch is None:
        return np.full(len(clusters), z_default, np.float32)
    v = np.atleast_1d(np.asarray(arrays[z_branch][iev], dtype=np.float32))
    if v.size == 1:
        return np.full(len(clusters), float(v[0]), np.float32)
    return np.array([v[c.meta["cluster_idx"]] for c in clusters], np.float32)


def correct_file(input_file, output_file, model, sim_cond, data_cond, scalar_vars=None, swap_xy=None,
                 output_frame="sim", min_integral=None, max_integral=None, step=200, seed=1234,
                 z_branch=None, tree_name="Events", device="cpu", verbose=True):
    """
    sim_cond = (z, alpha, lambda); data_cond = (P, T, H) oppure (z, P, T, H).
    z_branch: branch con la z vera (per evento o per cluster); sostituisce la z delle chiavi.
    Cluster fuori da [min_integral, max_integral] (sc_integral) sono copiati senza correzione.
    output_frame: "sim" = coordinate come nel tree originale; "data" = sistema dei dati (x<->y scambiati se swap_xy).
    """
    scalar_vars = scalar_vars or default_scalar_vars()
    swap_xy = default_swap_xy() if swap_xy is None else swap_xy
    sim_cond = tuple(float(v) for v in sim_cond)
    data_cond = tuple(float(v) for v in data_cond)
    if len(data_cond) == 3:
        data_cond = (sim_cond[0],) + data_cond
    swap_back = swap_xy and output_frame == "sim"
    branches = list(dict.fromkeys(BASE_BRANCHES + list(scalar_vars) + ([z_branch] if z_branch else [])))
    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
    t0, n_corr, n_copy, nev = time.time(), 0, 0, 0
    if seed is not None:
        torch.manual_seed(seed)
    with uproot.open(input_file) as fin, uproot.recreate(output_file) as fout:
        tree = fin[tree_name]
        created = False
        for arrays in tree.iterate(branches, step_size=step, library="np"):
            rows = []
            for iev in range(len(arrays["nSc"])):
                nsc = int(arrays["nSc"][iev])
                clusters = read_clusters(arrays, iev, scalar_vars, cond=sim_cond, swap_xy=swap_xy)
                sel = [((min_integral is None or c.integral >= min_integral) and
                        (max_integral is None or c.integral <= max_integral)) for c in clusters]
                todo = [c for c, s in zip(clusters, sel) if s]
                res = iter(())
                if todo:
                    z = _cluster_z(arrays, iev, todo, z_branch, sim_cond[0])
                    sc = np.column_stack([z, np.broadcast_to(sim_cond[1:], (len(todo), 2))])
                    dc = np.column_stack([z, np.broadcast_to(data_cond[1:], (len(todo), 3))])
                    res = iter(correct_clusters(model, todo, sc, dc, device=device))
                corrected = [(next(res), True) if s else (c.pix.copy(), False) for c, s in zip(clusters, sel)]
                n_corr += len(todo); n_copy += len(clusters) - len(todo)
                rows.append(_event_output(nsc, clusters, corrected, swap_back))
            chunk = {k: ak.Array([r[k] for r in rows]) for k in rows[0]}
            if not created:   # TTree esplicito (uproot >= 5.7 scriverebbe RNTuple)
                ftree = fout.mktree("Friend", {k: v.type.content for k, v in chunk.items()})
                created = True
            ftree.extend(chunk)
            nev += len(rows)
            if verbose:
                print(f"  {nev} eventi, {n_corr} cluster corretti, {n_copy} copiati ({time.time() - t0:.0f} s)", flush=True)
        fout["correction_info"] = json.dumps(dict(
            input=os.path.abspath(input_file), model_version=getattr(model, "model_version", "?"),
            sim_cond=sim_cond, data_cond=data_cond, swap_xy=swap_xy, output_frame=output_frame,
            min_integral=min_integral, max_integral=max_integral, seed=seed, z_branch=z_branch))
    return dict(events=nev, corrected=n_corr, copied=n_copy)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", help="file ROOT ricostruito di simulazione (tree Events)")
    p.add_argument("-o", "--output", default=None, help="friend in uscita (default: <input>_corr.root)")
    p.add_argument("--model", default="results/v47_run1/best_model.pt")
    p.add_argument("--sim-cond", type=float, nargs=3, required=True, metavar=("Z", "ALPHA", "LAMBDA"),
                   help="chiave della SIM: z [cm], alpha, lambda della digitizzazione (es. 50 0.0209 1350)")
    p.add_argument("--z-branch", default=None,
                   help="branch del tree con la z vera (MC truth), per evento o per cluster; sostituisce Z di --sim-cond")
    p.add_argument("--data-cond", type=float, nargs=3, required=True, metavar=("P", "T", "H"),
                   help="chiave dei dati verso cui correggere: P [bar], T [°C], H")
    p.add_argument("--min-integral", type=float, default=None, help="corregge solo cluster con sc_integral >= valore")
    p.add_argument("--max-integral", type=float, default=None)
    p.add_argument("--output-frame", choices=["sim", "data"], default="sim",
                   help="coordinate dei pixel nel friend: come il tree originale (sim) o nel sistema dei dati")
    swap = p.add_mutually_exclusive_group()
    swap.add_argument("--swap-xy", dest="swap_xy", action="store_true", default=None)
    swap.add_argument("--no-swap-xy", dest="swap_xy", action="store_false")
    p.add_argument("--step", type=int, default=200, help="eventi per blocco di lettura/scrittura")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    out = a.output or os.path.splitext(a.input)[0] + "_corr.root"
    if not os.path.exists(a.model):
        p.error(f"checkpoint {a.model} non trovato (i modelli non committati esistono solo sulla macchina del training)")
    model = load_transport_model(a.model, device=a.device)
    print(f"modello {a.model} ({model.model_version}); SIM {a.sim_cond} -> DATI {a.data_cond}")
    r = correct_file(a.input, out, model, a.sim_cond, a.data_cond, swap_xy=a.swap_xy, output_frame=a.output_frame,
                     min_integral=a.min_integral, max_integral=a.max_integral, step=a.step, seed=a.seed,
                     z_branch=a.z_branch, device=a.device)
    print(f"scritto {out}: {r['events']} eventi, {r['corrected']} cluster corretti, {r['copied']} copiati")


if __name__ == "__main__":
    main()
