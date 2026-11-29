"""Roll out the trained ACT policy in the Balni broom sim on unseen seeds."""
import sys, json
sys.path.append("/home/gixadmin/balni_sim/.venv/lib/python3.12/site-packages")   # sapien etc. AFTER container torch
sys.path.insert(0, "/home/gixadmin/balni_sim/broom")
import numpy as np, torch, imageio
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors
from scripted import Episode

CK = sys.argv[1] if len(sys.argv) > 1 else "/home/gixadmin/balni_sim/broom/runs/act_broom/checkpoints/last/pretrained_model"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 20
import os
OUT = os.environ.get("OUT", "/home/gixadmin/balni_sim/broom/eval")
import os; os.makedirs(OUT, exist_ok=True)
policy = ACTPolicy.from_pretrained(CK).to("cuda").eval()
pre, post = make_pre_post_processors(policy.config, pretrained_path=CK)

def img(x): return torch.from_numpy(x).permute(2, 0, 1).float().div(255)

results = []
for k in range(N):
    seed = 2000 + k                     # demos used 1000-1108, so these are unseen
    ep = Episode(seed); policy.reset(); frames = []; peak = 0.0
    for t in range(300):
        im = ep.images()
        obs = {"observation.state": torch.from_numpy(ep.state()),
               "observation.images.head": img(im["front"]), "observation.images.wrist": img(im["wrist"]),
               "task": "pick up the broom handle"}
        with torch.inference_mode():
            a = post(policy.select_action(pre(obs)))
        ep.apply(a.squeeze(0).cpu().numpy())
        peak = max(peak, float(ep.broom.get_pose().p[2]))
        if t % 2 == 0: frames.append(np.concatenate([im["debug"], im["front"], im["wrist"]], 1))
    ok = bool(ep.success())
    results.append(dict(seed=seed, success=ok, final_z=float(ep.broom.get_pose().p[2]), peak_z=peak,
                        latency=ep.latency, **{k2: float(np.round(v, 3)) for k2, v in ep.params.items() if np.isscalar(v)}))
    print(seed, "SUCCESS" if ok else "fail", round(peak, 3), flush=True)
    if k < 4 or not ok:
        imageio.mimsave(f"{OUT}/seed{seed}_{'ok' if ok else 'fail'}.mp4", frames, fps=25)
sr = np.mean([r["success"] for r in results])
print(f"success rate {sr:.0%} ({sum(r['success'] for r in results)}/{N})")
json.dump(dict(success_rate=float(sr), results=results), open(f"{OUT}/results.json", "w"), indent=1)
