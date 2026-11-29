"""Sweep torso lift (vertical_move) and allowed finger tilt; measure the expert IK's position error over the table region."""
import sys, json, time; sys.path.insert(0, "/home/gixadmin/balni_sim/broom")
import numpy as np
from scipy.optimize import least_squares
from scripted import Episode, ARM
from balni_env import TABLE_TOP, LIMITS
ep = Episode(0, render=False); W = np.load("/home/gixadmin/balni_sim/broom/ws.npz")
vi = ep.names.index("vertical_move"); link = ep.L["right_Fixed_Jaw"]
lim = np.array([LIMITS[[k for k in LIMITS if n.endswith(k)][0]] for n in ARM])
fwd_local = ep.R0.T @ np.array([0, -1, 0]); close_local = ep.R0.T @ np.array([1, 0, 0])

def fk(q):
    ep.pm.compute_forward_kinematics(q); T = ep.pm.get_link_pose(link).to_transformation_matrix()
    return T[:3, :3] @ ep.tcp_local[:3] + T[:3, 3], T[:3, :3]

# sanity: how does vertical_move move the TCP?
q = np.zeros(ep.rob.dof); p0, _ = fk(q); q[vi] = 0.1; p1, _ = fk(q)
print("vertical_move +0.1 moves TCP by", np.round(p1 - p0, 4), flush=True)

def ik(tcp, axis, lift, tilt_deg, q_init=None):
    q = np.zeros(ep.rob.dof); q[vi] = lift
    if q_init is not None: q[ep.ai] = q_init
    cos_t = np.cos(np.radians(tilt_deg))
    def res(x):
        q[ep.ai] = x; p, R = fk(q); f = R @ fwd_local
        down = -f[2]                                   # 1 = fingers straight down
        return np.r_[p - tcp, 0.3 * max(0.0, cos_t - down), 0.1 * np.dot(R @ close_local, axis)]
    cand = np.where(W["D"][:, 2] < -0.6)[0]
    near = cand[np.argsort(np.linalg.norm(W["P"][cand] + [0, 0, dz_per_lift * lift] - tcp, axis=1))[:8]]
    seeds = ([q_init] if q_init is not None else []) + [np.zeros(6)] + [W["X"][i] for i in near]
    best = None
    for sd in seeds:
        s = least_squares(res, np.clip(sd, -lim + 1e-3, lim - 1e-3), bounds=(-lim, lim))
        if best is None or s.cost < best.cost: best = s
    r = res(best.x); q[ep.ai] = best.x; _, R = fk(q)
    tilt = np.degrees(np.arccos(np.clip(-(R @ fwd_local)[2], -1, 1)))
    return best.x, float(np.linalg.norm(r[:3]) * 1000), float(tilt)

dz_per_lift = (p1 - p0)[2] / 0.1
pts = [(x, y, yd) for x in (-0.26, -0.22, -0.18, -0.14) for y in (-0.24, -0.20, -0.16) for yd in (0, 20, -20)]
out = []
for lift in (-0.25, -0.20, -0.15, -0.10, -0.05, 0.0, 0.05, 0.10):
    for tilt in (0, 15, 30):
        t0 = time.time(); errs = []; tilts = []
        for x, y, yd in pts:
            c = np.array([x, y, TABLE_TOP + 0.0125]); yaw = np.pi / 2 + np.radians(yd); ax = np.array([np.cos(yaw), np.sin(yaw), 0])
            xg, eg, tg = ik(c + [0, 0, 0.005], ax, lift, tilt)
            _, ep_, _ = ik(c + [0, 0, 0.10], ax, lift, tilt, xg)
            _, el, _ = ik(c + [0, 0, 0.12], ax, lift, tilt, xg)
            errs.append(max(eg, ep_, el)); tilts.append(tg)
        e = np.array(errs)
        row = dict(lift=lift, tilt=tilt, median_mm=float(np.median(e)), max_mm=float(e.max()), frac_under5=float((e < 5).mean()),
                   mean_grasp_tilt=float(np.mean(tilts)))
        out.append(row); print(row, f"({time.time()-t0:.0f}s)", flush=True)
json.dump(out, open("/home/gixadmin/balni_sim/broom/reach2.json", "w"), indent=1)
print("DONE")
