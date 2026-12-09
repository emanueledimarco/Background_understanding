import os
import argparse
import numpy as np
import uproot
import ROOT

def passes_selection_mask(arrays, iev, selection_cfg):
    """
    Calcola la maschera booleana dei supercluster che superano la selezione
    per l'evento `iev` in modo vettorializzato.
    """
    nSc = arrays["nSc"][iev]
    if nSc == 0:
        return np.array([], dtype=bool), []

    # Estrazione scalari per l'evento corrente
    sc_integral = np.asarray(arrays["sc_integral"][iev])
    sc_xmean = np.asarray(arrays["sc_xmean"][iev])
    sc_ymean = np.asarray(arrays["sc_ymean"][iev])
    sc_nhits = np.asarray(arrays["sc_nhits"][iev])
    sc_length = np.asarray(arrays["sc_length"][iev])
    sc_width = np.asarray(arrays["sc_width"][iev])
    redpix_idx = np.asarray(arrays["sc_redpixIdx"][iev])

    total_pixels_event = len(arrays["redpix_ix"][iev])

    # Calcolo del numero di pixel (npix) per ogni supercluster
    npix = np.zeros(nSc, dtype=int)
    slices = []
    for isc in range(nSc):
        start = int(redpix_idx[isc])
        end = int(redpix_idx[isc + 1]) if isc < nSc - 1 else total_pixels_event
        npix[isc] = end - start
        slices.append((start, end))

    if selection_cfg is None:
        return np.ones(nSc, dtype=bool), slices

    # Calcolo slimness evitando divisioni per zero
    with np.errstate(divide='ignore', invalid='ignore'):
        slimness = np.where(sc_length > 0, sc_width / sc_length, 0.0)

    # Maschera booleana vettoriale su tutti i supercluster dell'evento
    mask = (
        (sc_integral > selection_cfg["integral_min"]) & (sc_integral < selection_cfg["integral_max"]) &
        (sc_xmean > selection_cfg["x_min"]) & (sc_xmean < selection_cfg["x_max"]) &
        (sc_ymean > selection_cfg["y_min"]) & (sc_ymean < selection_cfg["y_max"]) &
        (npix > selection_cfg["min_npix"]) &
        (sc_nhits > selection_cfg["n_hits"]) &
        (sc_length > selection_cfg["length_min"]) & (sc_length < selection_cfg["length_max"]) &
        (slimness > selection_cfg["slimness_min"])
    )

    return mask, slices


def make_2dmap_fast_with_cuts(
    input_root_file,
    output_file,
    selection_cfg=None,
    tree_name="Events",
    width=4096,
    height_single_cam=2304
):
    total_height = height_single_cam * 3

    # 1. Lettura dal File ROOT
    # Carichiamo solo le variabili necessarie per i pixel e per la selezione
    branches_to_read = [
        "redpix_ix", "redpix_iy", "redpix_iz", "nSc", "sc_redpixIdx",
        "sc_integral", "sc_xmean", "sc_ymean", "sc_nhits", "sc_length", "sc_width"
    ]

    with uproot.open(input_root_file) as f_in:
        tree = f_in[tree_name]
        arrays = tree.arrays(branches_to_read, library="np")
        num_events = len(arrays["nSc"])

    print(f"Inizio elaborazione di {num_events} eventi...")

    # Inizializzazione file ROOT e Histograms di output
    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
    tfout = ROOT.TFile(output_file, "recreate")

    int2d  = ROOT.TH2D("int2d", "", 256, 0, width, 144 * 3, 0, total_height)
    occ2d  = ROOT.TH2D("occ2d", "", 256, 0, width, 144 * 3, 0, total_height)
    prof2d = ROOT.TH2D("prof2d", "Profile 2D (Mean Amplitude)", 256, 0, width, 144 * 3, 0, total_height)

    
    # 2. Loop sugli Eventi
    for iev in range(num_events):
        #if iev > 2: break
        
        if iev % 20 == 0:
            print(f"Evento {iev} / {num_events}")

        nSc = arrays["nSc"][iev]
        if nSc == 0:
            continue

        # Calcolo della maschera dei cluster che passano la selezione
        mask, slices = passes_selection_mask(arrays, iev, selection_cfg)

        selected_iscs = np.where(mask)[0]
        if len(selected_iscs) == 0:
            continue
            
        # Raccolta dei pixel di tutti i cluster selezionati dell'evento
        evt_x_list, evt_y_list, evt_q_list = [], [], []
        cam = iev % 3

        for isc in selected_iscs:
            start, end = slices[isc]
            
            x_pix = arrays["redpix_ix"][iev][start:end]
            y_pix = arrays["redpix_iy"][iev][start:end] + cam * height_single_cam
            q_pix = arrays["redpix_iz"][iev][start:end]

            evt_x_list.append(x_pix)
            evt_y_list.append(y_pix)
            evt_q_list.append(q_pix)

        # Concatenazione dei pixel dell'evento
        evt_x = np.concatenate(evt_x_list).astype(np.float64)
        evt_y = np.concatenate(evt_y_list).astype(np.float64)
        evt_q = np.concatenate(evt_q_list).astype(np.float64)
        evt_ones = np.ones_like(evt_x, dtype=np.float64)

        # 3. Riempimento veloce in C++ usando FillN di ROOT
        # Questo passa l'intero array di pixel direttamente al C++, 
        # azzerando l'overhead di Python!
        n_points = len(evt_x)
        int2d.FillN(n_points, evt_x, evt_y, evt_q)
        occ2d.FillN(n_points, evt_x, evt_y, evt_ones)


    prof2d.Divide(int2d, occ2d)

    # 4. Salvataggio
    tfout.cd()
    int2d.Write()
    occ2d.Write()
    prof2d.Write()
    tfout.Close()

    print(f"Completato! Mappe salvate in: {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()

    # Esempio di configurazione dei tagli (modifica con i tuoi valori)
    selection_cfg = {
        "integral_min": 0,
        "integral_max": 1e6,
        "x_min": 0,
        "x_max": 4096,
        "y_min": 0,
        "y_max": 2304,
        "min_npix": 5,
        "n_hits": 0,
        "length_min": 0,
        "length_max": 5000,
        "slimness_min": 0.0
    }

    make_2dmap_fast_with_cuts(
        input_root_file=args.input,
        output_file=args.output,
        selection_cfg=selection_cfg
    )
