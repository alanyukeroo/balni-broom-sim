import sys, itertools; sys.path.insert(0, "/home/gixadmin/balni_sim/broom")
import numpy as np, scripted
from scripted import Episode
N = int(sys.argv[1]); scripted.OW = 0.03; scripted.G_OPEN = -0.5
def run(dx, dy, dz, wide=False, base=4100):
    scripted.GRASP_DX, scripted.GRASP_DY, scripted.GRASP_DZ, scripted.WIDE = dx, dy, dz, wide; ok = 0
    for s in range(N):
        ep = Episode(base + s, render=False); traj, _ = ep.plan()
        for a in traj: ep.apply(a)
        for _ in range(50): ep.apply(traj[-1])
        ok += ep.success()
    return ok
for dx, dy, dz in itertools.product((-0.01, -0.015, -0.02), (0.0, -0.01), (0.005, -0.002)):
    print(f"dx={dx} dy={dy} dz={dz}: {run(dx, dy, dz)}/{N}", flush=True)
print("baseline v1 (0,0,0.005) OW=0.1:", end=" "); scripted.OW = 0.1; print(f"{run(0, 0, 0.005)}/{N}", flush=True)
