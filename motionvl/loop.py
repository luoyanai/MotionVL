import json
import os
import re

import numpy as np

from motionvl.rewards import RewardBundle


class NumericalGate:
    def __init__(self, min_return: float = 80.0, min_success: float = 0.55, min_len: float = 80.0) -> None:
        self.min_return = min_return
        self.min_success = min_success
        self.min_len = min_len

    def check(self, metrics: dict) -> tuple[bool, str]:
        ok = metrics["return"] >= self.min_return and metrics["success"] >= self.min_success and metrics["ep_len"] >= self.min_len
        reason = "ok" if ok else "return={:.3f} success={:.3f} len={:.2f}".format(metrics["return"], metrics["success"], metrics["ep_len"])
        return ok, reason


def critique_from_stats(stats: dict) -> dict:
    fallen = float(stats.get("fall_rate", 0.0)) > 0.2
    return {
        "alive": not fallen,
        "fallen": fallen,
        "progress": float(stats.get("progress", 0.0)),
        "heading_ok": float(stats.get("heading", 0.5)) > 0.4,
        "jerky": float(stats.get("smooth", 0.0)) < -0.2,
        "energy_high": float(stats.get("energy", 0.0)) < -0.3,
        "ee_aligned": float(stats.get("ee", 0.0)) > 0.4,
    }


def reject_hallucination(critique: dict, proposed: dict, known: set[str]) -> tuple[dict, str]:
    if critique.get("fallen") and critique.get("alive"):
        return {}, "contradictory_flags"
    cleaned = {}
    for key, value in proposed.items():
        if key not in known:
            continue
        if not np.isfinite(value):
            continue
        cleaned[key] = float(value)
    if not cleaned:
        return {}, "empty_update"
    return cleaned, "accepted"


class MotionVL:
    def __init__(self, bundle: RewardBundle, rel_max: float = 0.35) -> None:
        self.bundle = bundle
        self.rel_max = rel_max
        self.model = os.environ.get("MOTIONVL_LLM_MODEL", "gpt-4o")
        self.base = os.environ.get("MOTIONVL_LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.key = os.environ.get("MOTIONVL_LLM_API_KEY", "") or os.environ.get("OPENAI_API_KEY", "")
        self.history = []

    def propose(self, critique: dict, metrics: dict) -> dict[str, float]:
        if self.key:
            proposed = self._llm(critique, metrics)
        else:
            proposed = dict(self.bundle.scales)
            if critique.get("fallen"):
                proposed["alive"] = proposed.get("alive", 1.0) * 1.2
                if "dcm_tracking" in proposed:
                    proposed["dcm_tracking"] = proposed["dcm_tracking"] * 1.25
            if critique.get("jerky") and "smooth" in proposed:
                proposed["smooth"] = proposed["smooth"] * 1.2
            if not critique.get("heading_ok", True) and "heading" in proposed:
                proposed["heading"] = proposed["heading"] * 1.15
            if critique.get("progress", 1.0) < 0.3 and "vel_track" in proposed:
                proposed["vel_track"] = proposed["vel_track"] * 1.15
            if critique.get("ee_aligned") is False and "ee_near" in proposed:
                proposed["ee_near"] = proposed["ee_near"] * 1.2
        cleaned, status = reject_hallucination(critique, proposed, set(self.bundle.scales))
        accepted = self.bundle.set_scales(cleaned, self.rel_max) if cleaned else {}
        self.history.append({"status": status, "scales": dict(self.bundle.scales), "metrics": metrics})
        return accepted

    def _llm(self, critique: dict, metrics: dict) -> dict:
        import httpx

        system = "Return only JSON {\"scales\": {existing_key: float}}. Relative change per key must stay within +/-35%."
        user = json.dumps({"current": self.bundle.scales, "critique": critique, "metrics": metrics, "rel_max": self.rel_max})
        body = {
            "model": self.model,
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        with httpx.Client(timeout=60.0) as client:
            response = client.post(f"{self.base}/chat/completions", headers={"Authorization": f"Bearer {self.key}"}, json=body)
            response.raise_for_status()
            text = response.json()["choices"][0]["message"]["content"]
        text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
        return json.loads(text).get("scales", {})
