import pickle, sys, numpy as np, time
sys.path.insert(0, ".")
t=time.time()
b = pickle.load(open("data/cache/cygno_clusters_dataset.pkl", "rb"))
print("loaded in %.0f s" % (time.time()-t), flush=True)
rng = np.random.RandomState(0)
out = {"sim": {}, "data": {}, "metadata": dict(b.get("metadata", {}))}
out["metadata"].pop("sim_xy_swapped", None)
for z in (5.0, 15.0, 25.0, 35.0, 46.5):
    sk = [k for k in b["sim"] if abs(k[0]-z) < 1e-3 and abs(k[1]-0.0214) < 1e-4 and abs(k[2]-1450.) < 1e-3]
    for k in sk:
        cl = b["sim"][k]; idx = rng.choice(len(cl), min(3000, len(cl)), replace=False)
        out["sim"][k] = [cl[i] for i in idx]
    dk = sorted([k for k in b["data"] if abs(k[0]-z) < 1e-3], key=lambda k: -len(b["data"][k]))[:2]
    for k in dk:
        cl = b["data"][k]; idx = rng.choice(len(cl), min(3000, len(cl)), replace=False)
        out["data"][k] = [cl[i] for i in idx]
    print(z, "sim keys", sk, "data keys", dk, flush=True)
pickle.dump(out, open(sys.argv[1], "wb"))
print("saved", sys.argv[1], flush=True)
