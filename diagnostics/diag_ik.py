import sys; sys.path.insert(0, "/home/gixadmin/balni_sim/broom")
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot
from scripted import Episode, ARM
ep = Episode(0, render=False)
tgt = ep.broom.get_pose().p + [0, 0, 0.005]
link = ep.L["right_Fixed_Jaw"]; q = np.zeros(ep.rob.dof)
fwd_local = ep.R0.T @ np.array([0, -1, 0])
# closing direction at q=0 is world x; in link frame:
close_local = ep.R0.T @ np.array([1, 0, 0])
def fk(x):
    q[ep.ai] = x; ep.pm.compute_forward_kinematics(q); T = ep.pm.get_link_pose(link).to_transformation_matrix()
    return T[:3, :3] @ ep.tcp_local[:3] + T[:3, 3], T[:3, :3]
seeds = np.random.default_rng(0).uniform(-2.5, 2.5, (60, 6))
for lim in [1.9, 2.6, np.pi]:
    for mode in ["pos", "pos+down", "pos+down+close_y"]:
        def res(x):
            p, R = fk(x); r = [p - tgt]
            if "down" in mode: r.append(0.1 * (R @ fwd_local - [0, 0, -1]))
            if "close" in mode: r.append(0.1 * (np.abs((R @ close_local)[1:2]) - 1))   # fingers close across a handle lying along x... (|y|=1 means closing along y)
            return np.concatenate(r)
        best = min((least_squares(res, np.clip(s, -lim + 1e-3, lim - 1e-3), bounds=(-lim, lim)) for s in seeds), key=lambda s: s.cost)
        p, R = fk(best.x)
        print(f"lim {lim:.2f} {mode:18s} pos err {np.linalg.norm(p-tgt):.3f} finger {np.round(R@fwd_local,2)} close {np.round(R@close_local,2)} q {np.round(best.x,2)}")
