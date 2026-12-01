import numpy as np

from motionvl.rewards import RewardBundle


OBS_APPROACH = 101
OBS_EE = 132
ACT_DIM = 29


class SkillEnv:
    def __init__(self, skill: str, bundle: RewardBundle, n_env: int = 8, seed: int = 0) -> None:
        self.skill = skill
        self.bundle = bundle
        self.n = n_env
        self.rng = np.random.default_rng(seed)
        self.obs_dim = OBS_EE if skill == "pick_reach" else OBS_APPROACH
        self.act_dim = ACT_DIM
        self.h_des = {"jump": 0.62, "stand": 0.78, "run": 0.74, "straight_knee_walk": 0.78, "pick_reach": 0.78}[skill]
        self.cmd_speed = {"jump": 0.0, "stand": 0.0, "run": 0.9, "straight_knee_walk": 0.35, "pick_reach": 0.15}[skill]
        self.reset()

    def _obs(self) -> np.ndarray:
        phase = np.stack([np.sin(self.phase), np.cos(self.phase)], axis=1)
        base = np.concatenate(
            [
                self.q, self.dq, self.last_action,
                self.vel, self.ang, self.grav,
                self.cmd, phase,
            ],
            axis=1,
        )
        if self.skill != "pick_reach":
            return base.astype(np.float32)
        extra = np.concatenate([self.ee_err, self.rot_err, self.target_pose, self.q[:, 15:22], self.q[:, 22:29], self.grip, self.contact], axis=1)
        return np.concatenate([base, extra], axis=1).astype(np.float32)

    def reset(self):
        self.q = np.zeros((self.n, ACT_DIM))
        self.q[:, 3] = 0.3
        self.q[:, 9] = 0.3
        self.q[:, 18] = 0.8
        self.dq = np.zeros_like(self.q)
        self.last_action = np.zeros_like(self.q)
        self.vel = np.zeros((self.n, 3))
        self.ang = np.zeros((self.n, 3))
        self.grav = np.tile(np.array([0.0, 0.0, -1.0]), (self.n, 1))
        self.cmd = np.zeros((self.n, 3))
        self.cmd[:, 0] = self.cmd_speed
        self.phase = np.zeros(self.n)
        self.base_z = np.full(self.n, self.h_des)
        self.roll = np.zeros(self.n)
        self.pitch = np.zeros(self.n)
        self.yaw = np.zeros(self.n)
        self.swing_z = np.full(self.n, 0.02)
        self.t = np.zeros(self.n)
        self.target = np.stack([
            self.rng.uniform(0.35, 0.55, self.n),
            self.rng.uniform(-0.15, 0.25, self.n),
            self.rng.uniform(0.85, 1.15, self.n),
        ], axis=1)
        self.ee = np.tile(np.array([0.25, 0.18, 0.9]), (self.n, 1))
        self.grip = np.zeros((self.n, 1))
        self.contact = np.zeros((self.n, 3))
        self.ee_err = self.target - self.ee
        self.rot_err = np.zeros((self.n, 3))
        self.target_pose = np.concatenate([self.target, np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (self.n, 1))], axis=1)
        return self._obs()

    def step(self, action: np.ndarray):
        action = np.clip(action, -1.0, 1.0)
        self.dq = 0.85 * self.dq + 0.15 * action
        self.q = np.clip(self.q + 0.02 * self.dq, -2.8, 2.8)
        self.phase = (self.phase + 0.12) % (2 * np.pi)
        speed = self.cmd[:, 0]
        self.vel[:, 0] = 0.9 * self.vel[:, 0] + 0.1 * speed * (1.0 - 0.3 * np.abs(self.q[:, 3]))
        self.base_z = 0.92 * self.base_z + 0.08 * (self.h_des - 0.05 * np.maximum(self.q[:, 3], 0.0))
        if self.skill == "jump":
            self.swing_z = 0.04 + 0.08 * np.maximum(np.sin(self.phase), 0.0) + 0.02 * action[:, 4]
            self.base_z += 0.03 * np.maximum(np.sin(self.phase), 0.0)
        else:
            self.swing_z = 0.02 + 0.05 * np.maximum(np.sin(self.phase), 0.0)
        self.roll = 0.8 * self.roll + 0.02 * action[:, 1]
        self.pitch = 0.8 * self.pitch + 0.02 * action[:, 0]
        self.yaw += 0.02 * self.cmd[:, 2]
        heading = np.stack([np.cos(self.yaw), np.sin(self.yaw)], axis=1)
        rel = self.target[:, :2] - np.stack([self.vel[:, 0] * self.t, np.zeros(self.n)], axis=1)
        target_dir = rel / (np.linalg.norm(rel, axis=1, keepdims=True) + 1e-6)
        if self.skill == "pick_reach":
            self.ee += 0.04 * action[:, 15:18]
            self.ee_err = self.target - self.ee
            self.rot_err = 0.2 * action[:, 18:21]
        tau = 8.0 * self.dq
        info_rows = []
        rew = np.zeros(self.n, dtype=np.float32)
        for i in range(self.n):
            info = {
                "base_z": self.base_z[i], "roll": self.roll[i], "pitch": self.pitch[i],
                "cmd": self.cmd[i], "vel": self.vel[i], "yaw_rate": self.ang[i, 2],
                "h_des": self.h_des, "knee": self.q[i, 3], "tau": tau[i],
                "action": action[i], "last_action": self.last_action[i],
                "swing_z": self.swing_z[i], "swing_des": 0.08 if self.skill in ("run", "jump") else 0.04,
                "ee_pos_err": self.ee_err[i], "ee_rot_err": self.rot_err[i],
                "heading": heading[i], "target_dir": target_dir[i],
                "com_xy": np.array([0.0, 0.0]), "com_vel": self.vel[i, :2], "vrp_xy": np.array([0.02, 0.0]),
            }
            value, _ = self.bundle.compute(info)
            rew[i] = value
            info_rows.append(info)
        self.last_action = action.copy()
        self.t += 0.02
        done = (self.t > 4.0) | (self.base_z < 0.35)
        if np.any(done):
            self.t = np.where(done, 0.0, self.t)
            self.base_z = np.where(done, self.h_des, self.base_z)
            self.ee[done] = np.array([0.25, 0.18, 0.9])
            self.ee_err = self.target - self.ee
        success = np.linalg.norm(self.ee_err, axis=1) < 0.01 if self.skill == "pick_reach" else (np.abs(self.vel[:, 0] - self.cmd[:, 0]) < 0.15)
        return self._obs(), rew, done.astype(np.float32), {"success": success.astype(np.float32), "ep_len": self.t.copy()}
