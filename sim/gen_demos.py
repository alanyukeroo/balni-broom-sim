"""Generate scripted demos with domain randomization; keep only successes. Usage: gen_demos.py N_KEEP START_SEED OUTDIR"""
import sys, os, time; sys.path.insert(0, "/home/gixadmin/balni_sim/broom")
import numpy as np
from balni_env import write_fixed_urdf
from scripted import Episode
n_keep, seed, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
os.makedirs(out, exist_ok=True); write_fixed_urdf(); kept = len([f for f in os.listdir(out) if f.endswith(".npz")]); tried = 0
while kept < n_keep:
    t0 = time.time(); ep = Episode(seed); traj, _ = ep.plan(); S, A, H, W = [], [], [], []
    for a in traj:
        im = ep.images(); S.append(ep.state()); H.append(im["front"]); W.append(im["wrist"]); A.append(a.astype(np.float32)); ep.apply(a)
    ok = ep.success(); tried += 1
    if ok:
        np.savez_compressed(f"{out}/ep_{kept:03d}.npz", state=np.array(S), action=np.array(A), head=np.array(H), wrist=np.array(W), seed=seed,
                            params=str(ep.params), latency=ep.latency)
        kept += 1
    print(f"seed {seed} success {ok} kept {kept}/{tried} ({time.time()-t0:.1f}s)", flush=True); seed += 1
print("DONE", kept, tried, flush=True)
