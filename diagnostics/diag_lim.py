"""Is the IK error caused by orientation constraints, by my guessed joint limits, or by geometry?"""
import sys; sys.path.insert(0, "/home/gixadmin/balni_sim/broom")
import numpy as np
from scipy.optimize import least_squares
from scripted import Episode, ARM
from balni_env import TABLE_TOP, LIMITS
ep = Episode(0, render=False); W = np.load("/home/gixadmin/balni_sim/broom/ws.npz")
link = ep.L["right_Fixed_Jaw"]; fwd_local = ep.R0.T @ np.array([0, -1, 0]); close_local = ep.R0.T @ np.array([1, 0, 0])
LIM = np.array([LIMITS[[k for k in LIMITS if n.endswith(k)][0]] for n in ARM]); BIG = np.full(6, 3.1)
def fk(x):
    q = np.zeros(ep.rob.dof); q[ep.ai] = x; ep.pm.compute_forward_kinematics(q)
    T = ep.pm.get_link_pose(link).to_transformation_matrix(); return T[:3, :3] @ ep.tcp_local[:3] + T[:3, 3], T[:3, :3]
def solve(tcp, ax, lim, orient):
    def res(x):
        p, R = fk(x); r = p - tcp
        return np.r_[r, 0.1 * (R @ fwd_local - [0, 0, -1]), 0.1 * np.dot(R @ close_local, ax)] if orient else r
    rng = np.random.default_rng(0); best = None
    seeds = [np.zeros(6)] + [W["X"][i] for i in np.argsort(np.linalg.norm(W["P"] - tcp, axis=1))[:6]] + list(rng.uniform(-lim, lim, (12, 6)))
    for sd in seeds:
        s = least_squares(res, np.clip(sd, -lim + 1e-3, lim - 1e-3), bounds=(-lim, lim))
        if best is None or s.cost < best.cost: best = s
    p, R = fk(best.x); return np.linalg.norm(p - tcp) * 1000, np.degrees(np.arccos(np.clip(-(R @ fwd_local)[2], -1, 1))), best.x
print("TCP at q=0:", np.round(fk(np.zeros(6))[0], 3))
for lk in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_yaw_joint", "wrist_roll"):
    l = ep.links[[i for i, l in enumerate(ep.links) if l.name.endswith(lk.replace("_joint", "")) or l.name == "right_" + lk][0]] if False else None
for x, y in [(-0.22, -0.20), (-0.18, -0.20), (-0.22, -0.30), (-0.22, -0.35)]:
    tcp = np.array([x, y, TABLE_TOP + 0.0175]); ax = np.array([0, 1.0, 0])
    for name, lim, orient in [("pos-only, my limits", LIM, False), ("pos-only, +-3.1", BIG, False), ("full, my limits", LIM, True), ("full, +-3.1", BIG, True)]:
        e, t, q = solve(tcp, ax, lim, orient)
        at = [ARM[i].replace("right_", "") for i in range(6) if abs(abs(q[i]) - lim[i]) < 0.02]
        print(f"x={x} y={y} {name:22s} err={e:5.1f}mm tilt={t:5.1f}deg  q={np.round(q, 2)}  at-limit={at}", flush=True)
