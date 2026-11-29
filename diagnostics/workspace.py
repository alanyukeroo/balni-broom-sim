import sys; sys.path.insert(0, "/home/gixadmin/balni_sim/broom")
import numpy as np
from scripted import Episode
ep = Episode(0, render=False); link = ep.L["right_Fixed_Jaw"]; q = np.zeros(ep.rob.dof)
fwd_local = ep.R0.T @ np.array([0, -1, 0]); close_local = ep.R0.T @ np.array([1, 0, 0])
rng = np.random.default_rng(0); X = rng.uniform(-1.9, 1.9, (200000, 6)); P = np.zeros((len(X), 3)); D = np.zeros((len(X), 3)); C = np.zeros((len(X), 3))
for i, x in enumerate(X):
    q[ep.ai] = x; ep.pm.compute_forward_kinematics(q); T = ep.pm.get_link_pose(link).to_transformation_matrix()
    P[i] = T[:3, :3] @ ep.tcp_local[:3] + T[:3, 3]; D[i] = T[:3, :3] @ fwd_local; C[i] = T[:3, :3] @ close_local
np.savez("/home/gixadmin/balni_sim/broom/ws.npz", X=X, P=P, D=D, C=C)
for z0 in [0.45, 0.50, 0.55, 0.60]:
    m = (D[:, 2] < -0.9) & (np.abs(P[:, 2] - (z0 + 0.012)) < 0.015)
    s = P[m]
    if len(s) == 0: print(z0, "none"); continue
    H, xe, ye = np.histogram2d(s[:, 0], s[:, 1], bins=[np.arange(-0.6, 0.31, 0.05), np.arange(-0.5, 0.31, 0.05)])
    i, j = np.unravel_index(H.argmax(), H.shape)
    print(f"table {z0}: n={m.sum()} densest cell x={xe[i]:.2f}..{xe[i+1]:.2f} y={ye[j]:.2f}..{ye[j+1]:.2f} (count {int(H[i,j])}); y range {s[:,1].min():.2f}..{s[:,1].max():.2f}")
    # cells in front of robot (y < -0.15)
    front = s[s[:, 1] < -0.15]
    if len(front): print("    front-of-robot samples", len(front), "x median", np.round(np.median(front[:, 0]), 2), "y median", np.round(np.median(front[:, 1]), 2))
