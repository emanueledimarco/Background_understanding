#python -m application.flow_correction --input data/sim/recosim_2k/sim_2k_200_399/digi_5-5/iron_step3/reco_run00001_3D.root --output application/friend.root --sim-cond 15.0 0.0210 1350 --target-cond 15.0 0.98 295.0 1.5 --checkpoint ../../CygnoCorrections/results/configuration_limerun4_v2/saved_states/best_model.pt

import os
import json
import argparse
import numpy as np
import torch
import torch.nn.functional as F
import uproot
import awkward as ak
import ROOT

from data_reading.cluster import build_clusters_from_event
from training.clusterTraining import CygnoTransportModel, compute_physical_scalars_from_image, noise_threshold

def make_2dmap(
    input_root_file,
    output_file,
    scalar_vars=None,
    tree_name="Events",
    image_size=4096,
    device=None
):

    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    if scalar_vars is None:
        scalar_vars = ["sc_integral", "sc_rms", "sc_length", "sc_width",
                       "sc_xmean", "sc_ymean", "sc_nhits", "cam" ]

    # 1. Lettura File ROOT Nominale
    with uproot.open(input_root_file) as f_in:
        tree = f_in[tree_name]
        arrays = tree.arrays(library="np")
        num_events = len(arrays["nSc"])
        
    # Preparazione tensori delle condizioni
    # sim_cond: (z, alpha, lambda) -> shape (1, 3)
    # target_cond: (z, P, T, H)    -> shape (1, 4)
    sim_cond = [15.0, 0.0210, 1350]
    target_cond = [15.0, 0.98, 295.0, 1.5]
    sim_cond_t = torch.tensor(sim_cond, dtype=torch.float32).unsqueeze(0).to(device)
    data_cond_t = torch.tensor(target_cond, dtype=torch.float32).unsqueeze(0).to(device)

    tfout = ROOT.TFile(output_file,"recreate")
    prof2d = ROOT.TProfile2D("prof2d","",256,0,4096,144*3,0,2304*3)
    int2d = ROOT.TH2D("int2d","",256,0,4096,144*3,0,2304*3)
    occ2d = ROOT.TH2D("occ2d","",256,0,4096,144*3,0,2304*3)

    center = image_size // 2

    # 2. Processamento Evento per Evento
    for iev in range(num_events):
        print (f"event {iev}") 
        # Costruzione oggetti Cluster On-The-Fly (applica centramento xmean, ymean)
        clusters_evt = build_clusters_from_event(
            arrays=arrays,
            iev=iev,
            scalar_vars=scalar_vars,
            conditions=sim_cond,
            isdata=False,
            selection_cfg=None
        )

        ev_ix_corr = []
        ev_iy_corr = []
        ev_iz_corr = []
        ev_redpix_idx = [0]
        ev_npix = []

        for isc, cluster in enumerate(clusters_evt):
            if isc%10==0:
                print(f"iev = {iev}, cluster {isc}")
            # Converti il cluster in immagine 2D come nel dataset di training
            img_2d = cluster.to_image(image_size=image_size)

            # Estraggo le coordinate 2D e la carica dei pixel ricostruiti dal Flow
            y_indices, x_indices = np.where(img_2d > 0.0)
            q_values = img_2d[y_indices, x_indices]

            # Riconversione alle coordinate locali centrate
            local_x = x_indices - center
            local_y = y_indices - center

            cam = iev % 3
            # Ripristino coordinate globali aggiungendo xmean e ymean del supercluster originale
            global_x = local_x + cluster.xmean
            global_y = local_y + cluster.ymean + cam * 2304

            ev_ix_corr.extend(global_x)
            ev_iy_corr.extend(global_y)
            ev_iz_corr.extend(q_values)

            for ip in range(len(q_values)):
                prof2d.Fill(global_x[ip],global_y[ip],q_values[ip])
                int2d.Fill(global_x[ip],global_y[ip],q_values[ip])
                occ2d.Fill(global_x[ip],global_y[ip])

        #if iev>2: break
        
    # 4. Scrittura output
    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
    tfout.cd()
    prof2d.Write()
    int2d.Write()
    occ2d.Write()
    tfout.Close()
        


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generazione Friend Tree con collezioni redpix corrette tramite Transport Model")
    parser.add_argument("--input", type=str, required=True, help="Path del file ROOT di simulazione nominale")
    parser.add_argument("--output", type=str, required=True, help="Path del file ROOT Friend Tree di output")

    args = parser.parse_args()

    with open("cluster_training_list.json", "r") as file:
        json_data = json.load(file)
        
    all_cluster_variables = json_data["all_cluster_variables"]

    make_2dmap(
        input_root_file=args.input,
        output_file=args.output,
        scalar_vars=all_cluster_variables
    )
