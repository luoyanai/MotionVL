import numpy as np


def _exp(x: float, std: float) -> float:
    return float(np.exp(-((x / max(std, 1e-6)) ** 2)))


def omega(h: float) -> float:
    return float(np.sqrt(9.81 / max(h, 0.25)))


W_DCM = 0.35
SIGMA_DCM = 0.15
W_CP = 0.50
SIGMA_CP = 0.08
MIN_CMD_NORM = 0.05
N_STEP = 1
K_V = 0.03
Z0 = 0.78
GAIT_PERIOD = 0.8
STANCE_PHASE = 0.55
REL_UPDATE = 0.35
NUM_ENVS = 1024
NUM_STEPS = 24
CONTROL_HZ = 50
EPISODE_S = 40.0
ACTOR_HIDDEN = (512, 256, 128)
LR = 1.0e-3
GAMMA = 0.99
LAM = 0.95
CLIP = 0.2
ACTION_SCALE = 0.25


def _cmd_norm(info) -> float:
    return float(np.linalg.norm(np.asarray(info["cmd"][:2], dtype=np.float64)))


def _phase01(info) -> float:
    phase = float(info.get("phase", 0.0))
    if phase > 1.0:
        phase = (phase % (2.0 * np.pi)) / (2.0 * np.pi)
    return phase


def dcm_tracking(info) -> float:
    if _cmd_norm(info) <= MIN_CMD_NORM:
        return 0.0
    h = float(info.get("h_des", Z0))
    w = omega(h)
    xi = np.asarray(info.get("xi_rel", np.asarray(info["com_xy"]) + np.asarray(info["com_vel"]) / w), dtype=np.float64)
    des = np.asarray(info.get("xi_des", np.asarray(info["cmd"][:2], dtype=np.float64) / w), dtype=np.float64)
    error = float(np.sum((xi - des) ** 2))
    return float(np.exp(-error / (SIGMA_DCM ** 2)))


def nstep_cp(info) -> float:
    if _cmd_norm(info) <= MIN_CMD_NORM or not info.get("swing", True):
        return 0.0
    foot = np.asarray(info.get("foot", [info.get("swing_z", 0.0)]), dtype=np.float64)
    des = np.asarray(info.get("foot_des", [info.get("swing_des", 0.08)]), dtype=np.float64)
    foot_des = des + K_V * np.asarray(info.get("com_vel", np.zeros(des.shape)), dtype=np.float64)[: des.size]
    error = float(np.sum((foot - foot_des) ** 2))
    return float(np.exp(-error / (SIGMA_CP ** 2)))


def gait_reward(info) -> float:
    swing_z = float(info.get("swing_z", 0.0))
    if _phase01(info) < STANCE_PHASE:
        return float(np.exp(-((swing_z / 0.02) ** 2)))
    return float(np.exp(-((swing_z - float(info.get("swing_des", 0.08))) / 0.03) ** 2))


TERMS = {
    "alive": lambda info: 1.0 if info["base_z"] > 0.45 and abs(info["roll"]) < 0.6 and abs(info["pitch"]) < 0.6 else -5.0,
    "vel_track": lambda info: _exp(float(np.linalg.norm(info["cmd"][:2] - info["vel"][:2])), 0.25),
    "yaw_track": lambda info: _exp(abs(float(info["cmd"][2] - info["yaw_rate"])), 0.4),
    "height": lambda info: _exp(abs(float(info["base_z"] - info["h_des"])), 0.08),
    "straight_knee": lambda info: _exp(abs(float(info["knee"])), 0.35),
    "energy": lambda info: -0.0002 * float(np.sum(np.square(info["tau"]))),
    "smooth": lambda info: -0.01 * float(np.sum(np.square(info["action"] - info["last_action"]))),
    "foot_clear": lambda info: _exp(abs(float(info["swing_z"] - info["swing_des"])), 0.03),
    "balance": lambda info: _exp(float(np.hypot(info["roll"], info["pitch"])), 0.12),
    "ee_pos": lambda info: _exp(float(np.linalg.norm(info["ee_pos_err"])), 0.05),
    "ee_rot": lambda info: _exp(float(np.linalg.norm(info["ee_rot_err"])), 0.15),
    "ee_near": lambda info: _exp(float(np.linalg.norm(info["ee_pos_err"])), 0.012) if np.linalg.norm(info["ee_pos_err"]) < 0.08 else 0.0,
    "heading": lambda info: 0.5 * (float(np.dot(info["heading"], info["target_dir"])) + 1.0),
    "track_lin_vel_xy": lambda info: float(np.exp(-(np.linalg.norm(info["cmd"][:2] - info["vel"][:2]) ** 2) / (0.25 ** 2))),
    "track_lin_vel_x": lambda info: float(np.exp(-((info["cmd"][0] - info["vel"][0]) ** 2) / (0.25 ** 2))),
    "feet_clearance": lambda info: float(np.exp(-((info["swing_z"] - info["swing_des"]) ** 2) / (0.03 ** 2))),
    "gait": gait_reward,
    "dcm_tracking": dcm_tracking,
    "nstep_cp": nstep_cp,
    "feet_stumble": lambda info: float(info.get("stumble", 0.0)),
    "base_height": lambda info: abs(float(info["base_z"] - info.get("h_des", Z0))),
}


SKILLS = {
    "straight_knee_walk": {
        "alive": 2.0, "vel_track": 1.6, "yaw_track": 0.8, "height": 0.6, "straight_knee": 1.4,
        "energy": 1.0, "smooth": 1.0, "heading": 0.7, "dcm_tracking": W_DCM, "nstep_cp": W_CP,
    },
    "run": {
        "alive": 2.0, "vel_track": 2.0, "yaw_track": 0.5, "height": 0.4, "foot_clear": 1.1,
        "energy": 0.8, "smooth": 0.6, "dcm_tracking": W_DCM, "nstep_cp": W_CP,
    },
    "jump": {
        "alive": 2.2, "height": 1.2, "foot_clear": 1.6, "energy": 0.7, "smooth": 0.8, "balance": 1.0, "dcm_tracking": W_DCM,
    },
    "stand": {
        "alive": 2.0, "balance": 2.0, "height": 1.4, "vel_track": 1.2, "energy": 1.0, "smooth": 1.0,
    },
    "pick_reach": {
        "alive": 1.5, "ee_pos": 2.2, "ee_rot": 1.4, "ee_near": 1.8, "smooth": 0.8, "energy": 0.6,
        "heading": 0.5, "dcm_tracking": W_DCM, "nstep_cp": W_CP,
    },
}

WALK_SCALES = {
    "track_lin_vel_xy": 1.25,
    "track_lin_vel_x": 0.55,
    "feet_clearance": 1.25,
    "gait": 0.65,
    "dcm_tracking": W_DCM,
    "nstep_cp": W_CP,
    "feet_stumble": -0.85,
    "base_height": -14.0,
}


class RewardBundle:
    def __init__(self, scales: dict[str, float]) -> None:
        self.scales = {k: float(v) for k, v in scales.items() if k in TERMS}

    def compute(self, info: dict) -> tuple[float, dict]:
        parts = {}
        total = 0.0
        for name, scale in self.scales.items():
            value = float(TERMS[name](info))
            parts[name] = value
            total += scale * value
        return total, parts

    def set_scales(self, proposed: dict[str, float], rel_max: float = 0.35) -> dict:
        accepted = {}
        for key, value in proposed.items():
            if key not in self.scales:
                continue
            old = self.scales[key]
            lo, hi = old * (1.0 - rel_max), old * (1.0 + rel_max)
            clipped = float(np.clip(value, min(lo, hi), max(lo, hi)))
            self.scales[key] = clipped
            accepted[key] = clipped
        return accepted
