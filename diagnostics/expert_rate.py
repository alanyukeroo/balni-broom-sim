"""Expert success rate vs IK orientation weight. Usage: expert_rate.py N"""
import sys, time; sys.path.insert(0, "/home/gixadmin/balni_sim/broom")
import numpy as np, scripted
from scripted import Episode
N = int(sys.argv[1])
for wide in (False, True):
    scripted.WIDE = wide
    for ow in (0.1, 0.03, 0.01):
        scripted.OW = ow; ok = 0; errs = []; t0 = time.time()
        for s in range(N):
            ep = Episode(4000 + s, render=False); traj, _ = ep.plan(); errs.append(ep.last_err)
            for a in traj: ep.apply(a)
            for _ in range(50): ep.apply(traj[-1])
            ok += ep.success()
        print(f"wide={wide} ow={ow}: expert {ok}/{N}  lift-IK err median {np.median(errs)*1000:.1f}mm ({time.time()-t0:.0f}s)", flush=True)
