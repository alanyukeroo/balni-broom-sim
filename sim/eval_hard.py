"""Out-of-distribution stress test: ACT policy vs scripted expert, one shifted factor at a time + all combined.
Every override is sampled OUTSIDE the training range (not just a wider range)."""
import sys, json, os
sys.path.append("/home/gixadmin/balni_sim/.venv/lib/python3.12/site-packages")
sys.path.insert(0, "/home/gixadmin/balni_sim/broom")
import numpy as np, torch, imageio
import scripted
from scripted import Episode

CK = os.environ.get("CK", "/home/gixadmin/balni_sim/broom/runs/act_broom/checkpoints/last/pretrained_model")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 10
OUT = os.environ.get("OUT", "/home/gixadmin/balni_sim/broom/eval_hard"); os.makedirs(OUT, exist_ok=True)
CONDS = ["pos", "yaw", "heavy", "latency", "gains", "visual", "all"]

def out(rng, lo, hi):  # magnitude in [lo, hi] with random sign: outside the +-lo training band
    return float(rng.choice([-1, 1]) * rng.uniform(lo, hi))

def overrides(cond, seed):
    rng = np.random.default_rng(seed * 7919 + 13); o = {}; lat = None; cam = None
    if cond in ("pos", "all"):     o["broom_xy"] = (-0.20 + out(rng, 0.03, 0.06), -0.20 + out(rng, 0.02, 0.04))
    if cond in ("yaw", "all"):     o["broom_yaw"] = np.pi / 2 + out(rng, 0.25, 0.5)
    if cond in ("heavy", "all"):   o["broom_mass"] = rng.uniform(0.15, 0.30); o["com_offset"] = out(rng, 0.06, 0.10)
    if cond in ("latency", "all"): lat = int(rng.integers(3, 5))
    if cond in ("gains", "all"):   o["gain_scale"] = rng.choice([rng.uniform(0.5, 0.7), rng.uniform(1.3, 1.5)])
    if cond in ("visual", "all"):
        o["ambient"] = rng.choice([rng.uniform(0.15, 0.3), rng.uniform(0.6, 0.8)])
        o["table_rgb"] = tuple(rng.uniform(0.0, 1.0, 3)); o["broom_rgb"] = tuple(rng.uniform(0.0, 1.0, 3))
        cam = (np.array([out(rng, 0.015, 0.03) for _ in range(3)]), np.array([out(rng, 0.02, 0.04) for _ in range(3)]), out(rng, 0.05, 0.10))
    return o, lat, cam

_build = scripted.build
def make(seed, cond, render):
    o, lat, cam = overrides(cond, seed)
    scripted.build = lambda **kw: _build(**{**kw, **o})
    ep = Episode(seed, render=False); scripted.build = _build
    ep.params.update(o)
    if lat is not None: ep.latency = lat
    if cam is not None: ep.cam_jitter = cam
    if render: ep._cams()
    return ep

def expert(seed, cond):
    ep = make(seed, cond, False); traj, _ = ep.plan()
    for a in traj: ep.apply(a)
    for _ in range(100): ep.apply(traj[-1])
    return bool(ep.success())

from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors
policy = ACTPolicy.from_pretrained(CK).to("cuda").eval()
pre, post = make_pre_post_processors(policy.config, pretrained_path=CK)
def img(x): return torch.from_numpy(x).permute(2, 0, 1).float().div(255)

def run_policy(seed, cond):
    ep = make(seed, cond, True); policy.reset(); frames = []
    for t in range(300):
        im = ep.images()
        obs = {"observation.state": torch.from_numpy(ep.state()), "observation.images.head": img(im["front"]),
               "observation.images.wrist": img(im["wrist"]), "task": "pick up the broom handle"}
        with torch.inference_mode(): a = post(policy.select_action(pre(obs)))
        ep.apply(a.squeeze(0).cpu().numpy())
        if t % 2 == 0: frames.append(np.concatenate([im["debug"], im["front"], im["wrist"]], 1))
    return bool(ep.success()), frames, ep

summary, rows = {}, []
for cond in CONDS:
    pol, exp, saved_fail, saved_ok = [], [], False, False
    for k in range(N):
        seed = 3000 + k
        e = expert(seed, cond); p, frames, ep = run_policy(seed, cond)
        pol.append(p); exp.append(e)
        rows.append(dict(cond=cond, seed=seed, policy=p, expert=e, latency=ep.latency,
                         **{kk: (np.round(v, 3).tolist() if not np.isscalar(v) else float(np.round(v, 3))) for kk, v in ep.params.items()}))
        print(cond, seed, "policy", "OK" if p else "fail", "expert", "OK" if e else "fail", flush=True)
        if (not p and not saved_fail) or (p and not saved_ok and cond in ("all", "visual")):
            imageio.mimsave(f"{OUT}/{cond}_seed{seed}_{'ok' if p else 'fail'}.mp4", frames, fps=25)
            saved_fail |= not p; saved_ok |= p
    summary[cond] = dict(policy=float(np.mean(pol)), expert=float(np.mean(exp)), n=N)
    print("==", cond, summary[cond], flush=True)
json.dump(dict(summary=summary, rows=rows), open(f"{OUT}/results.json", "w"), indent=1)
print("DONE", json.dumps(summary))
