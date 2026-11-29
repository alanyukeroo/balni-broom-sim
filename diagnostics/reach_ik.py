"""Reachability map: run the expert's bounded IK (grasp, pre-grasp +10 cm, lift +12 cm) over a grid of broom x, y, yaw."""
import sys, json; sys.path.insert(0, "/home/gixadmin/balni_sim/broom")
import numpy as np
from scripted import Episode
from balni_env import TABLE_TOP
ep = Episode(0, render=False); q0 = np.zeros(ep.rob.dof)
def check(x, y, yaw, r=0.0115):
    c = np.array([x, y, TABLE_TOP + r + 0.001]); ax = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    qg, okg = ep.ik(c + [0, 0, 0.005], ax, q0); eg = ep.last_err
    qp, okp = ep.ik(c + [0, 0, 0.10], ax, qg); ep_ = ep.last_err
    ql, okl = ep.ik(c + [0, 0, 0.12], ax, qg); el = ep.last_err
    return dict(x=x, y=y, yaw_deg=float(np.degrees(yaw - np.pi / 2)), ok=[okg, okp, okl], err_mm=[round(e * 1000, 1) for e in (eg, ep_, el)])
out = []
for yd in (0, 15, -15, 29, -29):
    for y in np.round(np.arange(-0.26, -0.135, 0.02), 3):
        for x in np.round(np.arange(-0.28, -0.115, 0.02), 3):
            out.append(check(float(x), float(y), np.pi / 2 + np.radians(yd)))
    print("yaw", yd, "done", flush=True)
rows = json.load(open("/home/gixadmin/balni_sim/broom/eval_hard_v2/results.json"))["rows"]
cases = []
for r in rows:
    if r["cond"] in ("pos", "yaw", "all"):
        d = check(r["broom_xy"][0], r["broom_xy"][1], r["broom_yaw"], 0.0115); d.update(cond=r["cond"], seed=r["seed"], policy=r["policy"], expert=r["expert"]); cases.append(d)
json.dump(dict(grid=out, cases=cases), open("/home/gixadmin/balni_sim/broom/reach_ik.json", "w"))
print("DONE", sum(all(g["ok"]) for g in out), "/", len(out), "grid points reachable")
