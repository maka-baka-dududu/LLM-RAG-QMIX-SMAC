import json
import os
import re
import time


BUILTIN_TACTICS = [
    {
        "id": "focus_fire_low_hp",
        "content": "If one enemy is low durability, prefer FOCUS_FIRE to quickly reduce enemy DPS. Do not switch away from an already good attack unless a clearer low-HP target exists.",
        "tags": ["focus_fire", "low_enemy", "finishing", "target_priority"],
    },
    {
        "id": "protect_stalkers",
        "content": "In 3s5z, Zealots should absorb pressure while Stalkers preserve ranged DPS. If frontline collapses and Stalkers are exposed, prefer RETREAT or HOLD_POSITION over AGGRESSIVE.",
        "tags": ["3s5z", "stalker", "zealot", "frontline", "retreat", "hold_position"],
    },
    {
        "id": "frontline_advantage_push",
        "content": "If allied frontline is alive and average ally durability is not worse than enemy durability, AGGRESSIVE pressure can convert advantage, but avoid overriding good focus-fire attacks.",
        "tags": ["advantage", "frontline", "aggressive", "3s5z"],
    },
    {
        "id": "critical_retreat",
        "content": "RETREAT should be reserved for crisis states: low allied durability, exposed ranged units, or frontline gone. Overusing retreat often lowers win rate by giving up DPS.",
        "tags": ["retreat", "crisis", "low_ally", "frontline"],
    },
    {
        "id": "conservative_override",
        "content": "LLM/RAG guidance should be conservative with a trained QMIX policy: only override non-attack actions or obvious mistakes. Strong action replacement can destroy learned coordination.",
        "tags": ["qmix", "conservative", "override", "policy"],
    },
]


class ReviewMemory:
    def __init__(self, cfg=None):
        cfg = cfg or {}
        self.memory_path = cfg.get("memory_path", "/root/autodl-tmp/pymarl2_runs/review_memory.jsonl")
        self.max_size = int(cfg.get("memory_max_size", 200))
        self.similarity_threshold = float(cfg.get("memory_similarity_threshold", 0.75))
        self.min_review_return = float(cfg.get("memory_min_review_return", 18.0))
        self.min_review_words = int(cfg.get("memory_min_review_words", 8))
        self.max_review_per_query = int(cfg.get("memory_max_review_per_query", 1))
        self.review_query_min_score = float(cfg.get("memory_review_min_score", 1.5))
        self.only_win_reviews = bool(cfg.get("memory_only_win_reviews", True))
        self.review_cold_start_min_items = int(cfg.get("memory_review_cold_start_min_items", 5))
        self.review_tag_match_min = int(cfg.get("memory_review_tag_match_min", 1))
        self._items = []
        self._load()

    def _tokenize(self, text):
        return set(re.findall(r"[a-zA-Z0-9_]+", str(text).lower()))

    def _load(self):
        self._items = list(BUILTIN_TACTICS)
        if not os.path.exists(self.memory_path):
            return
        try:
            with open(self.memory_path, "r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    item = json.loads(line)
                    if item.get("content"):
                        self._items.append(item)
        except (OSError, json.JSONDecodeError):
            pass
        self._items = self._items[-self.max_size:]

    def _save_item(self, item):
        parent = os.path.dirname(self.memory_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(self.memory_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    def _similarity(self, a, b):
        ta = self._tokenize(a)
        tb = self._tokenize(b)
        if not ta or not tb:
            return 0.0
        return len(ta & tb) / float(len(ta | tb))

    def query(self, query_text, top_k=3):
        q_tokens = self._tokenize(query_text)
        scored_builtin = []
        scored_review = []
        review_count = sum(1 for item in self._items if item.get("source") == "review")
        for item in self._items:
            tags = set(str(t).lower() for t in item.get("tags", []))
            content = item.get("content", "")
            c_tokens = self._tokenize(content)
            score = len(q_tokens & tags) * 2 + len(q_tokens & c_tokens) * 0.25
            if score <= 0:
                continue
            if item.get("source") == "review":
                if review_count < self.review_cold_start_min_items:
                    continue
                meta = item.get("metadata", {}) or {}
                if self.only_win_reviews and not meta.get("won", False):
                    continue
                if float(meta.get("return", 0.0)) < self.min_review_return:
                    continue
                tag_overlap = len(q_tokens & tags)
                if tag_overlap < self.review_tag_match_min:
                    continue
                if score < self.review_query_min_score:
                    continue
                scored_review.append((score, content))
            else:
                scored_builtin.append((score, content))
        scored_builtin.sort(key=lambda pair: pair[0], reverse=True)
        scored_review.sort(key=lambda pair: pair[0], reverse=True)
        results = [content for _, content in scored_builtin[:max(0, top_k - self.max_review_per_query)]]
        results.extend(content for _, content in scored_review[: self.max_review_per_query])
        return results[:top_k]

    def add_review(self, summary, tags=None, metadata=None):
        summary = str(summary).strip()
        metadata = metadata or {}
        if not summary:
            return False
        cleaned = summary
        if cleaned.upper().startswith("MEMORY:"):
            cleaned = cleaned.split(":", 1)[1].strip()
        words = re.findall(r"[a-zA-Z0-9_]+", cleaned.lower())
        if len(words) < self.min_review_words:
            return False
        if self.only_win_reviews and not metadata.get("won", False):
            return False
        if float(metadata.get("return", 0.0)) < self.min_review_return:
            return False
        generic_bad = (
            "use default",
            "be conservative",
            "adapt to the situation",
            "maintain pressure",
            "focus on teamwork",
        )
        lower = cleaned.lower()
        if any(pat in lower for pat in generic_bad):
            return False
        for item in self._items:
            if item.get("source") == "review" and self._similarity(cleaned, item.get("content", "")) >= self.similarity_threshold:
                return False
        phase = str(metadata.get("phase", "")).lower()
        tags = list(tags or [])
        if phase and phase not in tags:
            tags.append(phase)
        item = {
            "id": "review_{}".format(int(time.time() * 1000)),
            "source": "review",
            "content": cleaned[:600],
            "tags": list(dict.fromkeys(tags or [])),
            "metadata": metadata,
            "created_at": time.time(),
        }
        self._items.append(item)
        if len(self._items) > self.max_size:
            self._items = self._items[-self.max_size:]
        self._save_item(item)
        return True

    def size(self):
        return len(self._items)
