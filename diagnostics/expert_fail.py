"""Classify why the scripted expert fails: pushed before close / closed but never lifted / lifted then slipped."""
import sys; sys.path.insert(0, "/home/gixadmin/balni_sim/broom")
import numpy as np, scripted, imageio
from scripted import Episode, TABLE_TOP
scripted.OW = 0.03
N = int(sys.argv[1]); stats = {}; saved = set()
for s in range(N):
    ep = Episode(4000 + s, render=True); traj, _ = ep.plan(); b0 = ep.broom.get_pose().p.copy()
    close_t = 100  # steps: 60 pre-grasp + 40 descend, then gripper closes
    zs, frames, push = [], [], 0.0; gmin = None
    for t, a in enumerate(traj):
        ep.apply(a); p = ep.broom.get_pose().p; zs.append(p[2])
        if t == close_t: push = float(np.linalg.norm(p[:2] - b0[:2])); gap_tcp = None
        if t % 3 == 0: im = ep.images(); frames.append(np.concatenate([im["debug"], im["wrist"]], 1))
    for _ in range(50): ep.apply(traj[-1]); zs.append(ep.broom.get_pose().p[2])
    zs = np.array(zs); peak = zs.max() - (TABLE_TOP + 0.012); final = zs[-1] - (TABLE_TOP + 0.012)
    g = ep.rob.get_qpos()[ep.gi]
    if ep.success(): kind = "success"
    elif push > 0.015: kind = "pushed_before_close"
    elif peak < 0.02: kind = "closed_never_lifted"
    else: kind = "lifted_then_slipped"
    stats[kind] = stats.get(kind, 0) + 1
    print(4000 + s, kind, f"push={push*100:.1f}cm peak={peak*100:.1f}cm final={final*100:.1f}cm grip_q={g:.2f} tilt-ok mass={ep.params['broom_mass']:.2f} gs={ep.params['gain_scale']:.2f} gf={ep.params['grip_force']:.1f}", flush=True)
    if kind not in saved and kind != "success":
        imageio.mimsave(f"/home/gixadmin/balni_sim/broom/expert_{kind}_{4000+s}.mp4", frames, fps=17); saved.add(kind)
print("STATS", stats)
