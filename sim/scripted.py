"""Scripted top-down grasp + lift of a broom handle with Balni's right AM-ARM200 arm."""
import sys; sys.path.insert(0, "/home/gixadmin/balni_sim/broom")
import numpy as np, sapien
from scipy.spatial.transform import Rotation as Rot
from balni_env import build, TABLE_TOP, write_fixed_urdf
ARM = ["right_shoulder_pan", "right_shoulder_lift", "right_elbow_flex", "right_wrist_flex", "right_wrist_yaw_joint", "right_wrist_roll"]
G_OPEN, G_CLOSE = -0.5, 1.3
TCP0_WORLD = np.array([-0.225, -0.35, 0.735])   # point between the jaws at q=0 (from mesh probe)
SUB = 5                                          # 250 Hz physics / 50 Hz control
import os; WIDE = os.environ.get("BALNI_WIDE") == "1"
# v3 expert: position-first IK + grasp-point correction (TCP probe was ~1.5 cm off); expert 21/50 -> 45/50 on held-out seeds
OW = float(os.environ.get("BALNI_OW", "0.03")); GRASP_DZ = -0.002; GRASP_DX = -0.015; GRASP_DY = 0.0   # IK orientation weight (vs position in metres)

class Episode:
    def __init__(self, seed, render=True):
        rng = np.random.default_rng(seed); self.rng = rng
        W = WIDE   # BALNI_WIDE=1: wider DR for the v2 dataset (positions/yaw/mass/gains/latency/visuals)
        self.params = dict(broom_xy=(-0.20 + rng.uniform(-(0.06 if W else 0.03), 0.06 if W else 0.03), -0.20 + rng.uniform(-(0.04 if W else 0.02), 0.04 if W else 0.02)),
                           broom_yaw=np.pi / 2 + rng.uniform(-(0.5 if W else 0.25), 0.5 if W else 0.25), broom_mass=rng.uniform(0.05, 0.30 if W else 0.15),
                           com_offset=rng.uniform(-(0.10 if W else 0.06), 0.10 if W else 0.06),
                           # domain randomization (Microduck-style): physics, actuators, visuals
                           broom_len=rng.uniform(0.26, 0.34), broom_r=rng.uniform(0.010, 0.013),
                           friction=rng.uniform(0.6, 1.2), gain_scale=rng.uniform(0.5 if W else 0.7, 1.5 if W else 1.3), grip_force=rng.uniform(2.0, 3.0),
                           table_rgb=tuple(rng.uniform(0.0 if W else 0.25, 1.0 if W else 0.8, 3)),
                           broom_rgb=tuple(rng.uniform(0, 1, 3)) if W else tuple(np.clip(np.array([0.85, 0.6, 0.15]) + rng.uniform(-0.15, 0.15, 3), 0, 1)),
                           ambient=rng.uniform(0.15 if W else 0.3, 0.8 if W else 0.6), light_dir=(rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5), -1), light=rng.uniform(0.6, 1.1))
        self.latency = int(rng.integers(0, 5 if W else 3)); self._queue = []                 # command delay in control steps
        k = 2 if W else 1
        self.cam_jitter = (rng.uniform(-0.015 * k, 0.015 * k, 3), rng.uniform(-0.02 * k, 0.02 * k, 3), rng.uniform(-0.05 * k, 0.05 * k))
        self.scene, self.rob, self.broom, self.names = build(**self.params)
        self.links = self.rob.get_links(); self.L = {l.name: i for i, l in enumerate(self.links)}
        self.pm = self.rob.create_pinocchio_model()
        self.ai = [self.names.index(n) for n in ARM]; self.gi = self.names.index("right_gripper")
        q0 = np.zeros(self.rob.dof); self.pm.compute_forward_kinematics(q0)
        T = self.pm.get_link_pose(self.L["right_Fixed_Jaw"]).to_transformation_matrix()
        self.R0 = T[:3, :3]; self.tcp_local = np.linalg.inv(T) @ np.r_[TCP0_WORLD, 1]
        self.joints = self.rob.get_active_joints(); self.cams = {}
        if render: self._cams()

    def _cams(self):
        dp, dt, dfov = self.cam_jitter
        def mk(name, w=320, h=240, fovy=1.0):
            c = sapien.render.RenderCameraComponent(w, h); c.set_fovy(fovy); c.near, c.far = 0.01, 5; return c
        from mani_skill.utils.sapien_utils import look_at
        front = mk("front", fovy=1.0 + dfov); e = sapien.Entity(); e.add_component(front); self.scene.add_entity(e)
        e.set_pose(look_at(np.array([0.0, -0.06, 1.10]) + dp, np.array([-0.18, -0.25, TABLE_TOP]) + dt).sp)     # head camera (front_camera link height)
        dbg = mk("debug"); e2 = sapien.Entity(); e2.add_component(dbg); self.scene.add_entity(e2)
        e2.set_pose(look_at([-0.85, -0.75, 0.80], [-0.15, -0.15, 0.50]).sp)
        wrist = mk("wrist", fovy=1.4); self.links[self.L["right_camera"]].entity.add_component(wrist)
        R = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]]); q = Rot.from_matrix(R).as_quat()   # cam x -> link z
        # lens face of the H65 camera mesh is at +z = 19.1 mm (14 mm round lens); sit just in front of it
        wrist.set_local_pose(sapien.Pose([0, 0, 0.0215], [q[3], q[0], q[1], q[2]])); wrist.near = 0.005
        self.cams = {"front": front, "wrist": wrist, "debug": dbg}

    def images(self):
        self.scene.update_render(); out = {}
        for k, c in self.cams.items():
            c.take_picture(); out[k] = (c.get_picture("Color")[..., :3].clip(0, 1) * 255).astype(np.uint8)
        return out

    _WS = None
    def ik(self, tcp_pos, handle_axis, q_init):
        """Bounded IK: TCP at tcp_pos, fingers pointing down, jaws closing across the handle.
        Seeded from a precomputed workspace sample set (ws.npz) to avoid local minima."""
        from scipy.optimize import least_squares
        from balni_env import LIMITS
        if Episode._WS is None: Episode._WS = np.load("/home/gixadmin/balni_sim/broom/ws.npz")
        W = Episode._WS
        lim = np.array([LIMITS[[k for k in LIMITS if n.endswith(k)][0]] for n in ARM])
        fwd_local = self.R0.T @ np.array([0, -1, 0]); close_local = self.R0.T @ np.array([1, 0, 0])
        link = self.L["right_Fixed_Jaw"]; q = q_init.copy()
        def fk(x):
            q[self.ai] = x; self.pm.compute_forward_kinematics(q)
            T = self.pm.get_link_pose(link).to_transformation_matrix()
            return T[:3, :3] @ self.tcp_local[:3] + T[:3, 3], T[:3, :3]
        def res(x):
            p, R = fk(x)
            w = globals()["OW"]; return np.r_[p - tcp_pos, w * (R @ fwd_local - [0, 0, -1]), w * np.dot(R @ close_local, handle_axis)]
        cand = np.where(W["D"][:, 2] < -0.8)[0]
        near = cand[np.argsort(np.linalg.norm(W["P"][cand] - tcp_pos, axis=1))[:8]]
        seeds = [q_init[self.ai]] + [W["X"][i] for i in near]
        best = None
        for sd in seeds:
            sol = least_squares(res, np.clip(sd, -lim + 1e-3, lim - 1e-3), bounds=(-lim, lim))
            # prefer low cost, then staying close to the previous waypoint
            score = sol.cost + 1e-4 * np.linalg.norm(sol.x - q_init[self.ai])
            if best is None or score < best[0]: best = (score, sol)
        sol = best[1]; q[self.ai] = sol.x; r = res(sol.x); self.last_err = np.linalg.norm(r[:3])
        return q.copy(), bool(np.linalg.norm(r[:3]) < 0.005 and np.linalg.norm(r[3:]) < 0.02)

    def plan(self):
        p = self.broom.get_pose(); c = p.p.copy()
        com_world = c   # grasp the geometric center; COM offset is what varies
        axis_yaw = Rot.from_quat([p.q[1], p.q[2], p.q[3], p.q[0]]).as_euler("xyz")[2]
        handle_axis = np.array([np.cos(axis_yaw), np.sin(axis_yaw), 0.0])
        q0 = np.zeros(self.rob.dof)
        qg, okg = self.ik(com_world + [GRASP_DX, GRASP_DY, GRASP_DZ], handle_axis, q0)          # grasp pose first
        qp, okp = self.ik(com_world + [0, 0, 0.10], handle_axis, qg)           # pre-grasp seeded from it
        ql, okl = self.ik(com_world + [0, 0, 0.12], handle_axis, qg)           # lift seeded from it
        wps = [(qp, okp), (qg, okg), (qg, okg), (ql, okl), (ql, okl)]
        pass
        g = [G_OPEN, G_OPEN, G_CLOSE, G_CLOSE, G_CLOSE]
        steps = [60, 40, 30, 50, 20]
        traj = []; prev = np.zeros(self.rob.dof); prev_g = G_OPEN
        for (qw, ok), gw, n in zip(wps, g, steps):
            for i in range(1, n + 1):
                a = i / n; qq = prev + (qw - prev) * a
                traj.append(np.r_[qq[self.ai], prev_g + (gw - prev_g) * a])
            prev, prev_g = qw, gw
        return np.array(traj), all(ok for _, ok in wps)

    def apply(self, action):
        self._queue.append(np.asarray(action)); action = self._queue[max(0, len(self._queue) - 1 - self.latency)]
        tgt = np.zeros(self.rob.dof); tgt[self.ai] = action[:6]; tgt[self.gi] = action[6]
        for j, v in zip(self.joints, tgt):
            if j.name in ARM or j.name == "right_gripper": j.set_drive_target(v)
        for _ in range(SUB): self.scene.step()

    def state(self):
        q = self.rob.get_qpos(); return np.r_[q[self.ai], q[self.gi]].astype(np.float32)

    def success(self):
        return self.broom.get_pose().p[2] > TABLE_TOP + 0.06

if __name__ == "__main__":
    import imageio
    write_fixed_urdf()
    ep = Episode(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
    traj, ok = ep.plan(); print("ik ok", ok, "params", {k: np.round(v, 3) for k, v in ep.params.items()})
    frames = []
    for t, a in enumerate(traj):
        ep.apply(a)
        if t % 2 == 0:
            im = ep.images(); frames.append(np.concatenate([im["debug"], im["front"], im["wrist"]], 1))
    print("broom z", round(float(ep.broom.get_pose().p[2]), 3), "success", ep.success())
    imageio.mimsave("/home/gixadmin/balni_sim/broom/ep_test.mp4", frames, fps=25)
