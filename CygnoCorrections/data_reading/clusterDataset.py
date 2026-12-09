import pickle
import random
import zlib

import numpy as np
import torch
from torch.utils.data import Dataset

from data_reading.cluster import swap_cluster_xy


def _read_sim_swap_flag(config_file="flow_configuration.yaml"):
    try:
        import yaml
        with open(config_file) as f:
            cfg = yaml.safe_load(f) or {}
        return bool((cfg.get("data_inputs") or {}).get("sim_swap_xy", False))
    except (OSError, ImportError):
        return False


def _split_clusters(clusters, key, split, val_fraction, seed):
    """Divisione train/val deterministica dei cluster di una chiave."""
    if split == "all" or val_fraction <= 0:
        return clusters
    n = len(clusters)
    if n < 2:
        return list(clusters) if split == "train" else []
    key_str = repr(tuple(float(x) for x in key))
    key_seed = (int(seed) + zlib.crc32(key_str.encode())) % (2**32)
    perm = np.random.RandomState(key_seed).permutation(n)
    n_val = min(max(int(round(val_fraction * n)), 1), n - 1)
    idx = perm[:n_val] if split == "val" else perm[n_val:]
    return [clusters[i] for i in np.sort(idx)]


class ConditionalClusterDataset(Dataset):

    def __init__(
        self,
        pkl_file,
        n_clusters=32,
        min_clusters_per_condition=10,
        transform=None,
        is_test=False,
        split="all",
        val_fraction=0.15,
        split_seed=12345,
        max_test_items=None,
        sim_swap_xy=None,
        radial_bins=None,
        image_center=(1152.0, 1152.0),
        min_clusters_per_bin=8,
    ):
        """
        pkl_file: percorso del .pkl oppure il bundle gia' caricato (dict),
                  per non caricarlo due volte in RAM (train + val).
        split: "all" (default, comportamento storico), "train" o "val".
               Per ogni chiave i cluster sono divisi in modo deterministico
               (seed = split_seed + crc32(chiave)): una frazione val_fraction
               va in "val", il resto in "train". Vale per SIM e DATA.
        max_test_items: con is_test=True, limita le combinazioni (sim, data)
               a un sottoinsieme fisso (seed = split_seed).
        sim_swap_xy: scambia x <-> y dei cluster SIM (pixel e centroide) per
               portarli nel sistema dei DATI. None = legge `sim_swap_xy` da
               data_inputs in flow_configuration.yaml (default False).
               Lo scambio e' fatto in place sul bundle e marcato in
               metadata["sim_xy_swapped"], quindi non viene ripetuto se lo
               stesso bundle serve a piu' dataset (train + val).
        radial_bins: bordi (in pixel) di anelli di distanza dal centro
               dell'immagine, es. [0, 300, 500, 650, 800, 2000]. Se dato, ogni
               elemento contiene cluster SIM e DATA dello stesso anello, cosi'
               la loss confronta cluster alla stessa posizione sull'immagine
               (necessario per correzioni ottiche che dipendono dal raggio).
               None = nessun vincolo (comportamento storico).
        """

        if split not in ("all", "train", "val"):
            raise ValueError(f"split non valido: {split!r}")

        self.n_clusters = n_clusters
        self.transform = transform
        self.is_test = is_test
        self.split = split

        # ---------------------------------
        # load cache
        # ---------------------------------
        if isinstance(pkl_file, dict):
            dataset_bundle = pkl_file
        else:
            with open(pkl_file, "rb") as f:
                dataset_bundle = pickle.load(f)

        if sim_swap_xy is None:
            sim_swap_xy = _read_sim_swap_flag()
        meta = dataset_bundle.setdefault("metadata", {})
        if sim_swap_xy and not meta.get("sim_xy_swapped", False):
            n_sw = 0
            for clusters in dataset_bundle["sim"].values():
                for c in clusters:
                    swap_cluster_xy(c)
                    n_sw += 1
            meta["sim_xy_swapped"] = True
            print(f"[ConditionalClusterDataset] SIM: scambiati x<->y su {n_sw} cluster")

        self.sim_dict = {
            k: _split_clusters(v, k, split, val_fraction, split_seed)
            for k, v in dataset_bundle["sim"].items()
        }
        self.data_dict = {
            k: _split_clusters(v, k, split, val_fraction, split_seed)
            for k, v in dataset_bundle["data"].items()
        }
        # la soglia si applica alla statistica totale della chiave,
        # cosi' train e val usano lo stesso insieme di chiavi
        n_tot_sim = {k: len(v) for k, v in dataset_bundle["sim"].items()}
        n_tot_data = {k: len(v) for k, v in dataset_bundle["data"].items()}
        self.metadata = dataset_bundle.get("metadata", {})
        self.target_scalars = [v.replace("sc_","") for v in self.metadata["features"]["flow_scalar_variables"]]
        
        # ---------------------------------
        # group keys by z
        # ---------------------------------
        self.sim_keys_by_z = {}
        self.data_keys_by_z = {}

        for key in self.sim_dict:

            z, alpha, lambda_ = key
            
            if n_tot_sim[key] < min_clusters_per_condition or not self.sim_dict[key]:
                continue

            self.sim_keys_by_z.setdefault(z, []).append(key)

        for key in self.data_dict:

            z, P, T, H = key

            if n_tot_data[key] < min_clusters_per_condition or not self.data_dict[key]:
                continue

            self.data_keys_by_z.setdefault(z, []).append(key)

        # ---------------------------------
        # keep only shared z
        # ---------------------------------
        self.shared_z = sorted(
            set(self.sim_keys_by_z.keys())
            & set(self.data_keys_by_z.keys())
        )

        if len(self.shared_z) == 0:
            raise RuntimeError(
                "No shared z values between sim and data."
            )

        # ---------------------------------
        # COSTRUIAMO UNA LISTA DETERMINISTICA DI COPPIE (SIM, DATA)
        # ---------------------------------
        self.all_combinations = []
        for z in self.shared_z:
            for s_k in self.sim_keys_by_z[z]:
                for d_k in self.data_keys_by_z[z]:
                    self.all_combinations.append({
                        "z": z,
                        "sim_key": s_k,
                        "data_key": d_k
                    })
        
        # ---------------------------------
        # anelli di raggio (opzionale)
        # ---------------------------------
        self.radial_bins = None if radial_bins is None else np.asarray(radial_bins, float)
        self.min_clusters_per_bin = int(min_clusters_per_bin)
        if self.radial_bins is not None:
            cx, cy = image_center
            # chiave -> lista (per anello) degli indici dei cluster
            self.sim_bins = {
                k: self._bin_index(self.sim_dict[k], cx, cy)
                for z_ in self.shared_z
                for k in self.sim_keys_by_z[z_]
            }
            self.data_bins = {
                k: self._bin_index(self.data_dict[k], cx, cy)
                for z_ in self.shared_z
                for k in self.data_keys_by_z[z_]
            }

        n_sim_used = sum(len(v) for v in self.sim_keys_by_z.values())
        n_data_used = sum(len(v) for v in self.data_keys_by_z.values())
        print(
            f"[ConditionalClusterDataset split={split}] chiavi usate "
            f"(soglia {min_clusters_per_condition} cluster): "
            f"SIM {n_sim_used}/{len(self.sim_dict)}, DATA {n_data_used}/{len(self.data_dict)}"
        )

        if (
            is_test
            and max_test_items is not None
            and len(self.all_combinations) > max_test_items
        ):
            rng = np.random.RandomState(split_seed)
            keep = np.sort(
                rng.choice(len(self.all_combinations), max_test_items, replace=False)
            )
            self.all_combinations = [self.all_combinations[i] for i in keep]

        # pseudo-length
        self.dataset_length = 100000

    def __len__(self):
        # Se siamo in test, la lunghezza corrisponde esattamente al numero di combinazioni reali!
        if self.is_test:
            return len(self.all_combinations)
        return self.dataset_length


    def cluster_scalars_to_tensor(self, cluster, keys_to_include=None):
        """
        Estrae gli scalari ordinati alfabeticamente.
        Se 'keys_to_include' è una lista/set di stringhe, estrae SOLO quelle chiavi
        per il calcolo della loss, ignorando le variabili di selezione o i metadati.
        """
        excluded = {"pix", "cond", "meta"}
        values = []
     
        # Selezioniamo le chiavi: o quelle esplicite (white-list) o tutte quelle nel dizionario
        available_keys = cluster.__dict__.keys()
        if keys_to_include is not None:
            # Prendiamo solo l'intersezione tra quelle richieste e quelle realmente presenti
            keys_to_process = [k for k in keys_to_include if k in available_keys]
        else:
            keys_to_process = [k for k in available_keys if k not in excluded]
     
        # Ordiniamo alfabeticamente per garantire il determinismo totale
        for k in sorted(keys_to_process):
            v = cluster.__dict__[k]
            if np.isscalar(v):
                values.append(float(v))
     
        return torch.tensor(values, dtype=torch.float32)
    

    def clusters_to_tensors(self, clusters, keys_to_include=None):

        pix = []
        scalars = []

        for c in clusters:

            p = torch.tensor(
                c.pix,
                dtype=torch.float32
            )

            if self.transform is not None:
                p = self.transform(p)

            pix.append(p)

            scalars.append(self.cluster_scalars_to_tensor(c,keys_to_include)
            )

        return pix, torch.stack(scalars)


    def _bin_index(self, clusters, cx, cy):
        """Per ogni anello di raggio, gli indici dei cluster che vi cadono."""
        r = np.array(
            [
                np.hypot(getattr(c, "xmean", cx) - cx, getattr(c, "ymean", cy) - cy)
                for c in clusters
            ],
            dtype=float,
        )
        ib = np.digitize(r, self.radial_bins) - 1
        return [np.flatnonzero(ib == b) for b in range(len(self.radial_bins) - 1)]

    def _sample_matched_bin(self, sim_key, data_key, rng, n, deterministic):
        """
        Sceglie un anello in cui SIM e DATA hanno abbastanza cluster
        (probabilita' proporzionale alla statistica DATA) e ne estrae n di ciascuno.
        Ritorna None se nessun anello e' utilizzabile.
        """
        sb, db = self.sim_bins[sim_key], self.data_bins[data_key]
        ok = [
            b for b in range(len(sb))
            if len(sb[b]) >= self.min_clusters_per_bin
            and len(db[b]) >= self.min_clusters_per_bin
        ]
        if not ok:
            return None
        w = np.array([len(db[b]) for b in ok], dtype=float)
        b = ok[rng.choice(len(ok), p=w / w.sum())]
        draw = rng if deterministic else np.random
        si = draw.choice(sb[b], n, replace=len(sb[b]) < n)
        di = draw.choice(db[b], n, replace=len(db[b]) < n)
        return (
            [self.sim_dict[sim_key][i] for i in si],
            [self.data_dict[data_key][i] for i in di],
        )

    def sample_clusters(self, cluster_list):

        replace = len(cluster_list) < self.n_clusters

        idx = np.random.choice(
            len(cluster_list),
            self.n_clusters,
            replace=replace
        )

        return [cluster_list[i] for i in idx]


    def __getitem__(self, idx):
        if self.is_test:
            # --- MODALITÀ TEST: Determinismo assoluto delle chiavi ---
            combo = self.all_combinations[idx]
            z = combo["z"]
            sim_key = combo["sim_key"]
            data_key = combo["data_key"]
            
            # Fissiamo un seed locale basato sull'indice per rendere riproducibile l'estrazione dei 32 cluster
            rng = np.random.RandomState(idx)

            matched = (
                self._sample_matched_bin(sim_key, data_key, rng, self.n_clusters, True)
                if self.radial_bins is not None
                else None
            )
            if matched is not None:
                sim_clusters, data_clusters = matched
                return {
                    "z": z,
                    "sim_cond": sim_key,
                    "data_cond": data_key,
                    "sim_clusters": sim_clusters,
                    "data_clusters": data_clusters,
                }

            sim_cluster_list = self.sim_dict[sim_key]
            sim_replace = len(sim_cluster_list) < self.n_clusters
            sim_idx = rng.choice(len(sim_cluster_list), self.n_clusters, replace=sim_replace)
            sim_clusters = [sim_cluster_list[i] for i in sim_idx]
            
            data_cluster_list = self.data_dict[data_key]
            data_replace = len(data_cluster_list) < self.n_clusters
            data_idx = rng.choice(len(data_cluster_list), self.n_clusters, replace=data_replace)
            data_clusters = [data_cluster_list[i] for i in data_idx]
            
        else:
            # --- MODALITÀ TRAINING: Stocastico con rng controllato ---
            rng = np.random.RandomState(idx)
            z = rng.choice(self.shared_z)
            
            # Recuperiamo le liste di chiavi disponibili per questo specifico z
            sim_options = self.sim_keys_by_z[z]
            data_options = self.data_keys_by_z[z]
            
            # Scegliamo un INDICE intero casuale per SIM e DATA
            idx_sim = rng.randint(0, len(sim_options))
            idx_data = rng.randint(0, len(data_options))
            
            # Estraiamo la chiave corrispondente (la tupla originale rimane intatta)
            sim_key = sim_options[idx_sim]
            data_key = data_options[idx_data]

            matched = (
                self._sample_matched_bin(sim_key, data_key, rng, self.n_clusters, False)
                if self.radial_bins is not None
                else None
            )
            if matched is not None:
                sim_clusters, data_clusters = matched
            else:
                sim_clusters = self.sample_clusters(self.sim_dict[sim_key])
                data_clusters = self.sample_clusters(self.data_dict[data_key])

        return {
            "z": z,
            "sim_cond": sim_key,
            "data_cond": data_key,
            "sim_clusters": sim_clusters,
            "data_clusters": data_clusters,
        }
