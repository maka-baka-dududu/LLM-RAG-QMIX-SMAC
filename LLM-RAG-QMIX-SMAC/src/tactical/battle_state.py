from collections import deque
import numpy as np

from .tactical_command import TacticalCommand


class BattleStateExtractor:
    def __init__(self, env, history_len=5):
        self.env = env
        self.history = deque(maxlen=history_len)
        self.last_phase = None
        self.last_command = TacticalCommand.DEFAULT
        self.step_idx = 0

    def reset(self):
        self.history.clear()
        self.last_phase = None
        self.last_command = TacticalCommand.DEFAULT
        self.step_idx = 0

    def update_last_command(self, command):
        self.last_command = command if isinstance(command, TacticalCommand) else TacticalCommand.DEFAULT

    def _unit_durability(self, unit):
        health = max(float(getattr(unit, "health", 0.0)), 0.0)
        shield = max(float(getattr(unit, "shield", 0.0)), 0.0)
        return health + shield

    def _unit_max_durability(self, unit):
        health_max = max(float(getattr(unit, "health_max", 1.0)), 1.0)
        shield_max = max(float(getattr(unit, "shield_max", 0.0)), 0.0)
        return health_max + shield_max

    def _role(self, unit):
        return "frontline" if self._unit_max_durability(unit) >= 120.0 else "backline"

    def _unit_summary(self, unit, unit_id):
        max_dur = max(self._unit_max_durability(unit), 1.0)
        dur = self._unit_durability(unit)
        return {
            "id": int(unit_id),
            "durability_ratio": float(dur / max_dur),
            "health": float(max(getattr(unit, "health", 0.0), 0.0)),
            "role": self._role(unit),
            "x": float(unit.pos.x),
            "y": float(unit.pos.y),
            "unit": unit,
        }

    def get_state(self, update_history=True):
        allies = []
        for agent_id in range(self.env.n_agents):
            unit = self.env.get_unit_by_id(agent_id)
            if unit is not None and getattr(unit, "health", 0.0) > 0:
                allies.append(self._unit_summary(unit, agent_id))

        enemies = []
        for enemy_id, unit in self.env.enemies.items():
            if unit is not None and getattr(unit, "health", 0.0) > 0:
                enemies.append(self._unit_summary(unit, enemy_id))

        ally_dur = [u["durability_ratio"] for u in allies]
        enemy_dur = [u["durability_ratio"] for u in enemies]
        state = {
            "step": self.step_idx,
            "ally_units": allies,
            "enemy_units": enemies,
            "ally_alive": len(allies),
            "enemy_alive": len(enemies),
            "avg_ally_durability": float(np.mean(ally_dur)) if ally_dur else 0.0,
            "avg_enemy_durability": float(np.mean(enemy_dur)) if enemy_dur else 0.0,
            "ally_frontline_alive": sum(1 for u in allies if u["role"] == "frontline"),
            "enemy_frontline_alive": sum(1 for u in enemies if u["role"] == "frontline"),
            "ally_backline_low": sum(1 for u in allies if u["role"] == "backline" and u["durability_ratio"] < 0.4),
            "enemy_backline_low": sum(1 for u in enemies if u["role"] == "backline" and u["durability_ratio"] < 0.4),
        }
        if state["ally_alive"] > state["enemy_alive"]:
            state["advantage"] = "ally"
        elif state["enemy_alive"] > state["ally_alive"]:
            state["advantage"] = "enemy"
        else:
            state["advantage"] = "even"

        if update_history:
            self.history.append({k: v for k, v in state.items() if k not in ("ally_units", "enemy_units")})
            self.step_idx += 1
        return state

    def _trend(self, state):
        if len(self.history) < 2:
            return {"ally_delta": 0.0, "enemy_delta": 0.0, "ally_trend": "stable", "enemy_trend": "stable"}
        old = self.history[0]
        ally_delta = state["avg_ally_durability"] - old.get("avg_ally_durability", state["avg_ally_durability"])
        enemy_delta = state["avg_enemy_durability"] - old.get("avg_enemy_durability", state["avg_enemy_durability"])

        def label(delta):
            if delta <= -0.15:
                return "rapidly_falling"
            if delta <= -0.05:
                return "falling"
            if delta >= 0.05:
                return "rising"
            return "stable"

        return {
            "ally_delta": ally_delta,
            "enemy_delta": enemy_delta,
            "ally_trend": label(ally_delta),
            "enemy_trend": label(enemy_delta),
        }

    def infer_phase(self, state):
        trend = self._trend(state)
        low_enemy = [u for u in state["enemy_units"] if u["durability_ratio"] < 0.3]
        low_ally = [u for u in state["ally_units"] if u["durability_ratio"] < 0.3]

        if low_enemy:
            return "finishing"
        if state["ally_frontline_alive"] == 0 and state["ally_backline_low"] > 0:
            return "crisis"
        if low_ally and state["avg_ally_durability"] < 0.35:
            return "crisis"
        if state["avg_ally_durability"] < 0.3 and (state["advantage"] == "enemy" or trend["ally_trend"] == "rapidly_falling"):
            return "crisis"
        if state["step"] < 6 and state["avg_ally_durability"] > 0.8 and state["avg_enemy_durability"] > 0.8:
            return "opening"
        if state["advantage"] == "ally" and state["avg_ally_durability"] >= state["avg_enemy_durability"]:
            return "advantage"
        return "stalemate"

    def rule_command(self, state):
        phase = self.infer_phase(state)
        low_enemy = sum(1 for u in state["enemy_units"] if u["durability_ratio"] < 0.3)
        low_ally = sum(1 for u in state["ally_units"] if u["durability_ratio"] < 0.3)

        if low_enemy > 0 or state["enemy_backline_low"] > 0:
            return TacticalCommand.FOCUS_FIRE
        if state["ally_frontline_alive"] == 0 and state["ally_backline_low"] > 0:
            return TacticalCommand.RETREAT
        if low_ally >= 2 and state["avg_ally_durability"] < 0.35:
            return TacticalCommand.RETREAT
        if state["advantage"] == "ally" and state["avg_ally_durability"] >= max(0.45, state["avg_enemy_durability"] - 0.05):
            return TacticalCommand.AGGRESSIVE
        if phase == "opening":
            return TacticalCommand.AGGRESSIVE
        if phase == "crisis":
            return TacticalCommand.RETREAT
        if phase == "finishing":
            return TacticalCommand.FOCUS_FIRE
        return TacticalCommand.FOCUS_FIRE
