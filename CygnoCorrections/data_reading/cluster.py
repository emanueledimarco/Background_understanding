import numpy as np
import uproot
import torch

class Cluster:
    def __init__(self, pix, scalars_dict, cond, meta=None):

        self.pix = pix.astype(np.float32)
        self.cond = np.array(cond, dtype=np.float32)
        self.meta = meta or {}

        # dinamically assign scalars as attributes (fallback, use 
        for k, v in scalars_dict.items():
            setattr(self, k.replace("sc_",""), float(v))

    def n_pixels(self):
        return len(self.pix)

    def to_image(self, image_size=64):

        img = np.zeros(
            (image_size, image_size),
            dtype=np.float32
        )
     
        center = image_size // 2
     
        x = np.round(self.pix[:, 0]).astype(int)
        y = np.round(self.pix[:, 1]).astype(int)
        q = self.pix[:, 2]
     
        x += center
        y += center
     
        valid = (
            (x >= 0)
            & (x < image_size)
            & (y >= 0)
            & (y < image_size)
        )
     
        x = x[valid]
        y = y[valid]
        q = q[valid]
     
        img[y, x] += q
     
        return img


def swap_cluster_xy(c):
    """
    Scambia x <-> y di un cluster (pixel centrati e centroide), in place.
    Serve a portare la SIM nel sistema di riferimento dei DATI: l'immagine
    SIM risulta trasposta rispetto a quella dei dati (verificato con
    l'occupancy della sorgente collimata, check_cluster_orientation.py).
    """
    c.pix[:, [0, 1]] = c.pix[:, [1, 0]]
    if hasattr(c, "xmean") and hasattr(c, "ymean"):
        c.xmean, c.ymean = c.ymean, c.xmean
    # eventuali immagini/scalari gia' in cache non sono piu' validi
    for k in [k for k in vars(c) if k.startswith("_cached")]:
        delattr(c, k)
    return c


def select_cluster(c, selection_cfg):

    #print (f"Going to make selection on cluster with int = {c.integral}, xmean = {c.xmean}, ymean = {c.ymean}, npix = {c.n_pixels()}, nhits = {c.nhits}")
    return (
        selection_cfg["integral_min"] < c.integral < selection_cfg["integral_max"]
        and selection_cfg["x_min"] < c.xmean < selection_cfg["x_max"]
        and selection_cfg["y_min"] < c.ymean < selection_cfg["y_max"]
        and c.n_pixels() > selection_cfg["min_npix"]
        and c.nhits > selection_cfg["n_hits"]
        and selection_cfg["length_min"] < c.length < selection_cfg["length_max"]
        and c.width / c.length > selection_cfg["slimness_min"]
    )

def build_clusters_from_event(
    arrays,
    iev,
    scalar_vars,
    conditions,
    isdata=False,
    selection_cfg=None
):

    clusters = []

    nSc = arrays["nSc"][iev]

    for isc in range(nSc):
        
        start = int(arrays["sc_redpixIdx"][iev][isc])

        # fine = primo indice valido (>= 0) successivo; i cluster senza pixel
        # salvati hanno sc_redpixIdx = -1 e non devono troncare il precedente.
        # Su file in cui tutti i cluster hanno pixel e' identico a idx[isc + 1].
        nxt = np.asarray(arrays["sc_redpixIdx"][iev][isc + 1:nSc])
        nxt = nxt[nxt > start]
        end = int(nxt[0]) if len(nxt) else len(arrays["redpix_ix"][iev])

        if start < 0 or end <= start:
            continue

        ix = arrays["redpix_ix"][iev][start:end]
        iy = arrays["redpix_iy"][iev][start:end]
        iz = arrays["redpix_iz"][iev][start:end]

        xmean = float(arrays["sc_xmean"][iev][isc])
        ymean = float(arrays["sc_ymean"][iev][isc])

        pix = np.stack([ix, iy, iz], axis=1).astype(np.float32)

        # centering (ONLY x,y)
        pix[:, 0] -= xmean
        pix[:, 1] -= ymean

        # ------------------------
        # scalars (GENERIC)
        # ------------------------
        scalars = {}
        for var in scalar_vars:
            # Estraiamo l'intero dato dell'evento corrente
            evt_data = arrays[var][iev]

            # Controlliamo se è un array/lista con un elemento per ogni supercluster
            if isinstance(evt_data, (list, np.ndarray)) and len(evt_data) == nSc:
                # Prendiamo lo scalare corrispondente esattamente a QUESTO cluster
                scalars[var] = float(evt_data[isc])
            elif isinstance(evt_data, (list, np.ndarray)) and len(evt_data) > isc:
                # Caso di fallback se l'array ha lunghezze asimmetriche
                scalars[var] = float(evt_data[isc])
            else:
                # Se è un valore singolo per tutto l'evento (es. variabili globali)
                scalars[var] = float(evt_data)

        scalars["npix"] = len(pix)
        
        # ------------------------
        # condition
        # ------------------------
        cluster = Cluster(
            pix=pix,
            scalars_dict=scalars,
            cond=conditions,
            meta={"event_idx": iev, "cluster_idx": isc}
        )

        # ------------------------
        # selection (OPTIONAL)
        # ------------------------
        if selection_cfg is not None:
            if not select_cluster(cluster, selection_cfg):
                continue

        clusters.append(cluster)

    return clusters


def extract_all_clusters(
    arrays,
    scalar_vars,
    conditions,
    isdata=False,
    selection_cfg=None
):

    all_clusters = []

    for iev in range(len(arrays["nSc"])):

        clusters_evt = build_clusters_from_event(
            arrays,
            iev,
            scalar_vars=scalar_vars,
            conditions=conditions,
            isdata=isdata,
            selection_cfg=selection_cfg
        )

        all_clusters.extend(clusters_evt)

    return all_clusters



def build_clusters_from_root_file(
    root_file,
    scalar_vars,
    conditions,
    isdata=False,
    selection_cfg=None
):

    #print (f"Will open the rootfile {root_file}")
    f = uproot.open(root_file)
    tree = f["Events"]

    arrays = tree.arrays(library="np")
    branches_to_read = [
        "nSc",
        "sc_redpixIdx",
        "redpix_ix",
        "redpix_iy",
        "redpix_iz",
        "sc_xmean",
        "sc_ymean",
    ] + list(scalar_vars)
    arrays = tree.arrays(branches_to_read, library="np")
    
    return extract_all_clusters(
        arrays,
        scalar_vars=scalar_vars,
        conditions=conditions,
        isdata=isdata,
        selection_cfg=selection_cfg
    )


def build_dataset_from_files(
    root_files,
    scalar_vars,
    conditions,
    isdata=False,
    selection_cfg=None
):

    all_clusters = []

    for f in root_files:

        clusters = build_clusters_from_root_file(
            f,
            scalar_vars=scalar_vars,
            conditions=conditions,
            isdata=isdata,
            selection_cfg=selection_cfg
        )

        all_clusters.extend(clusters)

    return all_clusters


def secondary_deposit_fraction(c, size=96, sigma=2.0, thr_abs=4.0, thr_rel=0.08):
    """
    Frazione della luce del cluster che sta in depositi SEPARATI da quello
    principale (es. due spot fusi dalla ricostruzione, pile-up).

    Immagine (carica >=0) smussata con una gaussiana di `sigma` px, soglia
    max(thr_abs, thr_rel * massimo smussato), componenti 8-connesse: il
    deposito principale e' la componente con piu' luce. La luce sotto soglia
    attorno al deposito principale NON conta come secondaria, quindi tracce
    lunghe e code diffuse restano a ~0.
    Ritorna (frazione, numero di componenti).
    """
    from scipy import ndimage

    img = np.zeros((size, size), np.float32)
    x = np.round(c.pix[:, 0]).astype(int) + size // 2
    y = np.round(c.pix[:, 1]).astype(int) + size // 2
    ok = (x >= 0) & (x < size) & (y >= 0) & (y < size)
    np.add.at(img, (y[ok], x[ok]), np.clip(c.pix[ok, 2], 0, None))
    tot = float(img.sum())
    if tot <= 0:
        return 0.0, 0
    sm = ndimage.gaussian_filter(img, sigma)
    lab, n = ndimage.label(sm > max(thr_abs, thr_rel * float(sm.max())), structure=np.ones((3, 3)))
    if n <= 1:
        return 0.0, n
    light = np.asarray(ndimage.sum(img, lab, index=np.arange(1, n + 1)))
    return float((light.sum() - light.max()) / tot), n
