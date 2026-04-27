import queue
import threading

from .deepseek_client import DeepSeekClient
from .review_memory import ReviewMemory
from .tactical_command import TacticalCommand, VALID_COMMANDS


COMMAND_PROMPT = (
    "You are a conservative tactical advisor for SMAC 3s5z battles controlled by a trained QMIX policy. "
    "Return exactly one command from FOCUS_FIRE, RETREAT, HOLD_POSITION, AGGRESSIVE, DEFAULT. "
    "Do not overrule the policy unless the state shows a clear tactical reason. "
    "Prefer DEFAULT when the rule recommendation is already reasonable."
)

REVIEW_PROMPT = (
    "Review one SMAC micromanagement episode. Produce one concise reusable memory in this format: "
    "MEMORY: <when this situation occurs, what tactical guidance is useful>. "
    "Keep it under 60 words and avoid duplicate generic advice."
)


class LLMRAGAdvisor:
    def __init__(self, cfg=None):
        cfg = cfg or {}
        self.cfg = cfg
        self.client = DeepSeekClient(cfg)
        self.memory = ReviewMemory(cfg)
        self.call_interval = int(cfg.get("call_interval_steps", 16))
        self.command_hold_steps = int(cfg.get("command_hold_steps", 4))
        self.top_k = int(cfg.get("rag_top_k", 3))
        self.enabled = bool(cfg.get("enabled", False)) and self.client.enabled
        self.allow_async = bool(cfg.get("async_llm", True))
        self.use_review_memory = bool(cfg.get("use_review_memory", False))
        self.review_only_win_or_high_reward = bool(cfg.get("review_only_win_or_high_reward", True))
        self.high_reward_threshold = float(cfg.get("high_reward_threshold", 15.0))
        self._step = 0
        self._last_command = TacticalCommand.DEFAULT
        self._hold_remaining = 0
        self._pending = False
        self._result_queue = queue.Queue(maxsize=4)
        self._episode_trace = []
        self.metrics = {
            "llm_queries_started": 0,
            "llm_results_applied": 0,
            "llm_default_results": 0,
            "rag_queries": 0,
            "review_attempts": 0,
            "review_saved": 0,
            "review_skipped": 0,
            "llm_failures": 0,
        }

    def reset(self):
        self._step = 0
        self._last_command = TacticalCommand.DEFAULT
        self._hold_remaining = 0
        self._pending = False
        self._episode_trace = []
        while not self._result_queue.empty():
            try:
                self._result_queue.get_nowait()
            except queue.Empty:
                break

    def get_metrics(self):
        data = dict(self.metrics)
        data["review_memory_size"] = self.memory.size()
        data["deepseek_enabled"] = 1 if self.client.enabled else 0
        return data

    def _command_from_text(self, text):
        raw = str(text).upper()
        for command in VALID_COMMANDS:
            if command in raw:
                return TacticalCommand(command)
        return None

    def _state_to_text(self, state, rule_command):
        phase = state.get("phase", "unknown")
        return (
            "map=3s5z phase={phase} rule={rule} ally_alive={ally_alive} enemy_alive={enemy_alive} "
            "ally_dur={ally_dur:.3f} enemy_dur={enemy_dur:.3f} ally_front={ally_front} "
            "enemy_front={enemy_front} ally_back_low={ally_back_low} enemy_back_low={enemy_back_low} "
            "advantage={advantage}"
        ).format(
            phase=phase,
            rule=rule_command.value,
            ally_alive=state.get("ally_alive", 0),
            enemy_alive=state.get("enemy_alive", 0),
            ally_dur=state.get("avg_ally_durability", 0.0),
            enemy_dur=state.get("avg_enemy_durability", 0.0),
            ally_front=state.get("ally_frontline_alive", 0),
            enemy_front=state.get("enemy_frontline_alive", 0),
            ally_back_low=state.get("ally_backline_low", 0),
            enemy_back_low=state.get("enemy_backline_low", 0),
            advantage=state.get("advantage", "even"),
        )

    def _should_query(self, state, rule_command):
        if not self.enabled:
            return False
        if self._pending:
            return False
        if self._step % max(1, self.call_interval) != 0:
            return False
        phase = state.get("phase", "")
        if phase in ("crisis", "finishing", "advantage"):
            return True
        if state.get("enemy_backline_low", 0) > 0 or state.get("ally_backline_low", 0) > 0:
            return True
        return rule_command in (TacticalCommand.RETREAT, TacticalCommand.AGGRESSIVE)

    def _build_prompt(self, state_text, contexts, rule_command):
        ctx_text = "\n".join("- " + c[:240] for c in contexts)
        return (
            "State: {state}\n"
            "Rule recommendation: {rule}\n"
            "Retrieved memory:\n{ctx}\n"
            "Answer with exactly one command. Use DEFAULT if no clear override is needed."
        ).format(state=state_text, rule=rule_command.value, ctx=ctx_text or "- none")

    def _async_query(self, state_text, contexts, rule_command):
        try:
            text = self.client.chat(COMMAND_PROMPT, self._build_prompt(state_text, contexts, rule_command))
            command = self._command_from_text(text)
            if command is None:
                self.metrics["llm_failures"] += 1
                command = TacticalCommand.DEFAULT
            try:
                self._result_queue.put_nowait(command)
            except queue.Full:
                pass
        finally:
            self._pending = False

    def command(self, state, rule_command):
        self._step += 1
        state = dict(state)
        state["phase"] = state.get("phase") or "unknown"
        state_text = self._state_to_text(state, rule_command)
        self._episode_trace.append(state_text)
        if len(self._episode_trace) > 64:
            self._episode_trace = self._episode_trace[-64:]

        while not self._result_queue.empty():
            try:
                result = self._result_queue.get_nowait()
            except queue.Empty:
                break
            if result == TacticalCommand.DEFAULT:
                self.metrics["llm_default_results"] += 1
            else:
                self._last_command = result
                self._hold_remaining = self.command_hold_steps
                self.metrics["llm_results_applied"] += 1

        if self._hold_remaining > 0:
            self._hold_remaining -= 1
            return self._last_command

        if self._should_query(state, rule_command):
            contexts = self.memory.query(state_text, top_k=self.top_k)
            self.metrics["rag_queries"] += 1
            self.metrics["llm_queries_started"] += 1
            self._pending = True
            if self.allow_async:
                thread = threading.Thread(target=self._async_query, args=(state_text, contexts, rule_command))
                thread.daemon = True
                thread.start()
            else:
                self._async_query(state_text, contexts, rule_command)

        return rule_command

    def review_episode(self, episode_return=0.0, won=False):
        if not self.use_review_memory:
            return False
        self.metrics["review_attempts"] += 1
        if self.review_only_win_or_high_reward and (not won) and episode_return < self.high_reward_threshold:
            self.metrics["review_skipped"] += 1
            return False
        if not self.client.enabled:
            self.metrics["review_skipped"] += 1
            return False
        trace = "\n".join(self._episode_trace[-12:])
        prompt = "episode_return={:.3f} won={}\nRecent states:\n{}".format(float(episode_return), bool(won), trace)
        text = self.client.chat(REVIEW_PROMPT, prompt, max_tokens=96, temperature=0.0)
        if not text:
            self.metrics["llm_failures"] += 1
            return False
        tags = ["review", "3s5z"]
        lower = text.lower()
        for tag in ("focus_fire", "retreat", "hold_position", "aggressive", "frontline", "stalker", "zealot", "advantage", "crisis", "finishing"):
            if tag in lower or tag.replace("_", " ") in lower:
                tags.append(tag)
        metadata = {
            "return": float(episode_return),
            "won": bool(won),
            "trace_len": len(self._episode_trace),
            "phase": "unknown",
        }
        for state_text in reversed(self._episode_trace):
            if "phase=" in state_text:
                try:
                    metadata["phase"] = state_text.split("phase=", 1)[1].split(" ", 1)[0].strip()
                except Exception:
                    metadata["phase"] = "unknown"
                break
        saved = self.memory.add_review(text, tags=tags, metadata=metadata)
        if saved:
            self.metrics["review_saved"] += 1
        else:
            self.metrics["review_skipped"] += 1
        return saved
