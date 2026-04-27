import numpy as np

from .battle_state import BattleStateExtractor
from .tactical_command import TacticalCommand

try:
    from .llm_rag_advisor import LLMRAGAdvisor
except ImportError:
    LLMRAGAdvisor = None


class TacticalGuidance:
    def __init__(self, env, cfg=None):
        self.env = env
        self.cfg = cfg or {}
        self.enabled = bool(self.cfg.get("enabled", False))
        self.mode = self.cfg.get("mode", "fsm")
        self.apply_in_train = bool(self.cfg.get("apply_in_train", False))
        self.apply_in_test = bool(self.cfg.get("apply_in_test", True))
        self.force_attack_when_available = bool(self.cfg.get("force_attack_when_available", True))
        self.prefer_backline = bool(self.cfg.get("prefer_backline", True))
        self.min_retreat_durability = float(self.cfg.get("min_retreat_durability", 0.22))
        self.only_override_non_attack = bool(self.cfg.get("only_override_non_attack", True))
        self.retreat_only_low_durability = bool(self.cfg.get("retreat_only_low_durability", True))
        self.extractor = BattleStateExtractor(env)
        self.advisor = None
        llm_cfg = self.cfg.get("llm_rag", {}) if isinstance(self.cfg.get("llm_rag", {}), dict) else {}
        if self.mode == "llm_rag" and LLMRAGAdvisor is not None:
            merged_cfg = dict(llm_cfg)
            merged_cfg["enabled"] = True
            self.advisor = LLMRAGAdvisor(merged_cfg)
        self.command = TacticalCommand.DEFAULT
        self.metrics = {
            "tactical_overrides": 0,
            "tactical_focus_fire": 0,
            "tactical_retreat": 0,
            "tactical_aggressive": 0,
            "tactical_hold": 0,
            "llm_queries_started": 0,
            "llm_results_applied": 0,
            "rag_queries": 0,
            "review_saved": 0,
        }

    def reset(self):
        self.extractor.reset()
        self.command = TacticalCommand.DEFAULT
        for key in self.metrics:
            self.metrics[key] = 0
        if self.advisor is not None:
            self.advisor.reset()

    def get_stats(self):
        stats = dict(self.metrics)
        if self.advisor is not None:
            stats.update(self.advisor.get_metrics())
        return stats

    def review_episode(self, episode_return=0.0, won=False):
        if self.advisor is None:
            return False
        return self.advisor.review_episode(episode_return=episode_return, won=won)

    def _distance_sq(self, a, b):
        dx = float(a.pos.x) - float(b.pos.x)
        dy = float(a.pos.y) - float(b.pos.y)
        return dx * dx + dy * dy

    def _legal_actions(self, avail):
        return [idx for idx, ok in enumerate(avail) if ok]

    def _attackable_targets(self, avail, enemy_units):
        targets = []
        n_no_attack = self.env.n_actions_no_attack
        for enemy in enemy_units:
            action_idx = n_no_attack + enemy["id"]
            if 0 <= action_idx < len(avail) and avail[action_idx] == 1:
                targets.append((action_idx, enemy))
        return targets

    def _target_priority_key(self, unit_summary):
        backline_rank = 0 if (self.prefer_backline and unit_summary["role"] == "backline") else 1
        near_death_rank = 0 if unit_summary["durability_ratio"] < 0.35 else 1
        return (near_death_rank, backline_rank, unit_summary["durability_ratio"], unit_summary["health"])

    def _choose_focus_attack(self, avail, enemy_units):
        attackable = self._attackable_targets(avail, enemy_units)
        if not attackable:
            return None
        return sorted(attackable, key=lambda item: self._target_priority_key(item[1]))[0][0]

    def _direction_action_towards(self, src, dst, avail):
        dx = float(dst.pos.x) - float(src.pos.x)
        dy = float(dst.pos.y) - float(src.pos.y)
        candidates = []
        if abs(dx) >= abs(dy):
            candidates.extend([4 if dx > 0 else 5, 3 if dy > 0 else 2])
        else:
            candidates.extend([3 if dy > 0 else 2, 4 if dx > 0 else 5])
        candidates.extend([4, 5, 3, 2, 1])
        for act in candidates:
            if 0 <= act < len(avail) and avail[act] == 1:
                return act
        return None

    def _direction_action_away(self, src, dst, avail):
        dx = float(src.pos.x) - float(dst.pos.x)
        dy = float(src.pos.y) - float(dst.pos.y)
        candidates = []
        if abs(dx) >= abs(dy):
            candidates.extend([4 if dx > 0 else 5, 3 if dy > 0 else 2])
        else:
            candidates.extend([3 if dy > 0 else 2, 4 if dx > 0 else 5])
        candidates.extend([5, 4, 2, 3, 1])
        for act in candidates:
            if 0 <= act < len(avail) and avail[act] == 1:
                return act
        return None

    def _nearest_enemy(self, unit, enemy_units):
        if not enemy_units:
            return None
        return min(enemy_units, key=lambda enemy: self._distance_sq(unit, enemy["unit"]))

    def _best_global_target(self, enemy_units):
        if not enemy_units:
            return None
        return sorted(enemy_units, key=self._target_priority_key)[0]

    def _apply_command_to_agent(self, agent_id, current_action, avail, state, command):
        legal = self._legal_actions(avail)
        if not legal:
            return int(current_action), False
        unit = self.env.get_unit_by_id(agent_id)
        if unit is None or getattr(unit, "health", 0.0) <= 0:
            return int(current_action), False
        enemies = state["enemy_units"]
        if not enemies:
            return int(current_action), False

        original = int(current_action)
        if self.only_override_non_attack and original >= self.env.n_actions_no_attack:
            return original, False
        focus_attack = self._choose_focus_attack(avail, enemies)
        nearest_enemy = self._nearest_enemy(unit, enemies)
        global_target = self._best_global_target(enemies)
        chosen = None

        if command == TacticalCommand.FOCUS_FIRE:
            chosen = focus_attack
            self.metrics["tactical_focus_fire"] += 1
        elif command == TacticalCommand.AGGRESSIVE:
            chosen = focus_attack
            if chosen is None and global_target is not None:
                chosen = self._direction_action_towards(unit, global_target["unit"], avail)
            self.metrics["tactical_aggressive"] += 1
        elif command == TacticalCommand.RETREAT:
            unit_summary = None
            for ally in state["ally_units"]:
                if ally["id"] == agent_id:
                    unit_summary = ally
                    break
            if unit_summary is not None and self.retreat_only_low_durability and unit_summary["durability_ratio"] >= self.min_retreat_durability:
                return original, False
            if focus_attack is not None and unit_summary is not None and unit_summary["durability_ratio"] >= self.min_retreat_durability:
                chosen = focus_attack
            elif nearest_enemy is not None:
                chosen = self._direction_action_away(unit, nearest_enemy["unit"], avail)
            self.metrics["tactical_retreat"] += 1
        elif command == TacticalCommand.HOLD_POSITION:
            chosen = focus_attack
            if chosen is None and 1 in legal:
                chosen = 1
            self.metrics["tactical_hold"] += 1

        if chosen is None:
            if self.force_attack_when_available and focus_attack is not None:
                chosen = focus_attack
            else:
                return original, False

        chosen = int(chosen)
        if chosen != original and 0 <= chosen < len(avail) and avail[chosen] == 1:
            self.metrics["tactical_overrides"] += 1
            return chosen, True
        return original, False

    def guide_actions(self, actions, test_mode=False):
        if not self.enabled:
            return actions
        if test_mode and not self.apply_in_test:
            return actions
        if (not test_mode) and not self.apply_in_train:
            return actions
        if self.mode not in ("fsm", "llm_rag"):
            return actions

        state = self.extractor.get_state(update_history=True)
        phase = self.extractor.infer_phase(state)
        state["phase"] = phase
        command = self.extractor.rule_command(state)
        if self.mode == "llm_rag" and self.advisor is not None:
            command = self.advisor.command(state, command)
        self.command = command
        self.extractor.update_last_command(command)

        guided = np.array(actions, dtype=np.int64).copy()
        avail_actions = self.env.get_avail_actions()
        for agent_id in range(self.env.n_agents):
            guided_action, _ = self._apply_command_to_agent(
                agent_id,
                guided[agent_id],
                avail_actions[agent_id],
                state,
                command,
            )
            guided[agent_id] = guided_action
        return guided
