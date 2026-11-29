"""Expert success vs gripper opening and grasp-point offset (OW=0.03)."""
import sys, itertools; sys.path.insert(0, "/home/gixadmin/balni_sim/broom")
import numpy as np, scripted
from scripted import Episode
N = int(sys.argv[1]); scripted.OW = 0.03
def run(gopen, dz, dx=0.0, dy=0.0, wide=False):
    scripted.G_OPEN, scripted.GRASP_DZ, scripted.GRASP_DX, scripted.GRASP_DY, scripted.WIDE = gopen, dz, dx, dy, wide
    ok = 0; gq = []
    for s in range(N):
        ep = Episode(4000 + s, render=False); traj, _ = ep.plan()
        for a in traj: ep.apply(a)
        for _ in range(50): ep.apply(traj[-1])
        ok += ep.success(); gq.append(ep.rob.get_qpos()[ep.gi])
    return ok, np.round(np.percentile(gq, [10, 50, 90]), 2)
for gopen, dz in itertools.product((-0.5, -0.8), (0.005, -0.002, 0.012)):
    ok, gq = run(gopen, dz); print(f"open={gopen} dz={dz}: {ok}/{N}  grip_q p10/50/90={gq}", flush=True)
# where do misses sit? try shifting the grasp point horizontally
for dx, dy in ((0.01, 0), (-0.01, 0), (0, 0.01), (0, -0.01)):
    ok, gq = run(-0.8, 0.005, dx, dy); print(f"open=-0.8 dx={dx} dy={dy}: {ok}/{N}", flush=True)
