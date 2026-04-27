import json
import os
import re
import threading
import urllib.error
import urllib.request


class DeepSeekClient:
    def __init__(self, cfg=None):
        cfg = cfg or {}
        self.api_key = (os.environ.get("DEEPSEEK_API_KEY") or cfg.get("api_key", "") or "").strip()
        self.api_base = (cfg.get("api_base") or "https://api.deepseek.com").rstrip("/")
        self.model = cfg.get("model", "deepseek-chat")
        self.timeout = float(cfg.get("request_timeout", 20))
        self.max_tokens = int(cfg.get("max_tokens", 16))
        self.temperature = float(cfg.get("temperature", 0.0))
        self.enabled = bool(self.api_key)
        self._lock = threading.Lock()
        self.last_error = ""
        if self.enabled and not self._valid_api_key(self.api_key):
            self.enabled = False
            self.last_error = "invalid_api_key_format"

    def _valid_api_key(self, key):
        if not key:
            return False
        if not re.match(r"^[A-Za-z0-9_\-\.]+$", key):
            return False
        if "你的" in key or "API" in key or "Key" in key:
            return False
        return True

    def chat(self, system_prompt, user_prompt, max_tokens=None, temperature=None):
        if not self.enabled:
            return ""
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": int(max_tokens if max_tokens is not None else self.max_tokens),
            "temperature": float(temperature if temperature is not None else self.temperature),
        }
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.api_base + "/chat/completions",
            data=data,
            headers={
                "Authorization": "Bearer {}".format(self.api_key),
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = resp.read().decode("utf-8", errors="replace")
            parsed = json.loads(body)
            return parsed["choices"][0]["message"]["content"].strip()
        except (urllib.error.URLError, urllib.error.HTTPError, KeyError, IndexError, json.JSONDecodeError, TimeoutError, UnicodeEncodeError, ValueError) as exc:
            with self._lock:
                self.last_error = "{}: {}".format(type(exc).__name__, exc)
            return ""

    def healthy(self):
        return self.enabled and not self.last_error

    def short_status(self):
        if not self.enabled:
            return "disabled_no_api_key"
        if self.last_error:
            return "error:{}".format(self.last_error[:120])
        return "ready:{}".format(self.model)
