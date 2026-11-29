import sys, time; sys.path.insert(0, "/home/gixadmin/balni_sim/broom")
import numpy as np
from balni_env import write_fixed_urdf, build
write_fixed_urdf()
t0 = time.time(); scene, rob, broom, names = build(); print("build s", round(time.time() - t0, 1))
links = rob.get_links(); L = {l.name: i for i, l in enumerate(links)}
pm = rob.create_pinocchio_model()
print("shapes fixed/moving:", len(links[L["right_Fixed_Jaw"]].get_collision_shapes()), len(links[L["right_Moving_Jaw"]].get_collision_shapes()))
def local_verts(link):
    out = []
    for s in link.get_collision_shapes():
        v = s.get_vertices() * s.get_scale(); M = s.get_local_pose().to_transformation_matrix()
        out.append(v @ M[:3, :3].T + M[:3, 3])
    return np.concatenate(out)
VF = local_verts(links[L["right_Fixed_Jaw"]]); VM = local_verts(links[L["right_Moving_Jaw"]])
gi = names.index("right_gripper")
def world(name, V, q):
    pm.compute_forward_kinematics(q); T = pm.get_link_pose(L[name]).to_transformation_matrix()
    return V @ T[:3, :3].T + T[:3, 3], T
q = np.zeros(rob.dof)
F, TF = world("right_Fixed_Jaw", VF, q)
print("fixed jaw origin", np.round(TF[:3, 3], 3), "world extents min", np.round(F.min(0), 3), "max", np.round(F.max(0), 3))
for gv in [-0.5, 0.0, 0.3, 0.6, 1.0, 1.5]:
    q[gi] = gv; M, TM = world("right_Moving_Jaw", VM, q)
    print(f"g={gv:+.1f} moving extents min {np.round(M.min(0),3)} max {np.round(M.max(0),3)}")
