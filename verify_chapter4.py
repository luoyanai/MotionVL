import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from motionvl.loop import reject_hallucination
from motionvl.ppo import PPOConfig
from motionvl.rewards import (
    ACTION_SCALE,
    CLIP,
    CONTROL_HZ,
    EPISODE_S,
    GAMMA,
    LAM,
    LR,
    MIN_CMD_NORM,
    NUM_ENVS,
    NUM_STEPS,
    REL_UPDATE,
    SIGMA_CP,
    SIGMA_DCM,
    WALK_SCALES,
    W_CP,
    W_DCM,
    Z0,
    RewardBundle,
    dcm_tracking,
    nstep_cp,
    omega,
)

def _cmd_is_small(info):
    return float(np.linalg.norm(info["cmd"][:2])) <= MIN_CMD_NORM


failures = []


def check(name, ok):
    if not ok:
        failures.append(name)


cfg = PPOConfig()
check("ppo lr", cfg.lr == LR == 1.0e-3)
check("ppo steps", cfg.num_steps == NUM_STEPS == 24)
check("ppo hidden", cfg.hidden == (512, 256, 128))
check("ppo gamma lam clip", cfg.gamma == GAMMA == 0.99 and cfg.lam == LAM == 0.95 and cfg.clip == CLIP == 0.2)
check("train scale", NUM_ENVS == 1024 and CONTROL_HZ == 50 and EPISODE_S == 40.0 and ACTION_SCALE == 0.25)
check("stability weights", WALK_SCALES["dcm_tracking"] == W_DCM == 0.35 and WALK_SCALES["nstep_cp"] == W_CP == 0.50)
check("other walk weights", WALK_SCALES["track_lin_vel_xy"] == 1.25 and WALK_SCALES["feet_clearance"] == 1.25 and WALK_SCALES["gait"] == 0.65 and WALK_SCALES["feet_stumble"] == -0.85 and WALK_SCALES["base_height"] == -14.0)
w = omega(Z0)
cmd = np.array([0.2, 0.0, 0.0])
stopped = {"cmd": np.zeros(3), "vel": np.zeros(3), "com_xy": np.zeros(2), "com_vel": np.zeros(2), "h_des": Z0}
moving = {
    "cmd": cmd,
    "vel": cmd,
    "com_xy": np.zeros(2),
    "com_vel": np.zeros(2),
    "h_des": Z0,
    "xi_rel": cmd[:2] / w,
    "xi_des": cmd[:2] / w,
    "swing": True,
    "swing_z": 0.08,
    "swing_des": 0.08,
    "foot": np.array([0.08]),
    "foot_des": np.array([0.08]),
    "phase": 0.2,
    "base_z": Z0,
}
check("dcm gated when stopped", dcm_tracking(stopped) == 0.0 and _cmd_is_small(stopped))
check("dcm one when matched", abs(dcm_tracking(moving) - 1.0) < 1e-8)
check("cp one when matched", abs(nstep_cp(moving) - 1.0) < 1e-6)
check("sigmas", SIGMA_DCM == 0.15 and SIGMA_CP == 0.08 and MIN_CMD_NORM == 0.05)
bundle = RewardBundle(dict(WALK_SCALES))
bundle.set_scales({"dcm_tracking": 10.0, "unknown_term": 3.0}, REL_UPDATE)
check("relative clip 35 percent", abs(bundle.scales["dcm_tracking"] - 0.35 * 1.35) < 1e-9)
check("unknown key dropped", "unknown_term" not in bundle.scales)
cleaned, status = reject_hallucination({"fallen": True, "alive": True}, {"dcm_tracking": 1.0}, {"dcm_tracking"})
check("hallucination rejected", cleaned == {} and status == "contradictory_flags")
if failures:
    raise SystemExit("chapter 4 mismatch: " + ", ".join(failures))
print("chapter 4 verified", {"w_dcm": W_DCM, "w_cp": W_CP, "num_envs": NUM_ENVS})
