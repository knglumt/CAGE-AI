"""Minimal chat client for Gemini (OpenAI-compatible endpoint); API key and model come from appconfig.json."""
from __future__ import annotations

import json
import random
import re
import threading
import time

import requests


class LLMError(RuntimeError):
    pass


class LLMFatal(LLMError):
    """Configuration problem (bad key, unknown/retired model, wrong URL): retrying other files is pointless."""


class LLMClient:
    def __init__(self, cfg: dict):
        url = (cfg.get("llm_url") or "").strip().rstrip("/")
        if not url:
            raise LLMError("llm_url is empty in appconfig.json")
        if not url.endswith("/chat/completions"):
            url += "/chat/completions"
        self.url = url
        self.key = cfg.get("api_key", "")
        self.model = cfg.get("model", "")
        self.temperature = cfg.get("temperature", 0)
        self.timeout = cfg.get("timeout_seconds", 180)
        # TLS: company gateways often re-sign traffic with their own CA ("self-signed certificate in certificate chain")
        ca = (cfg.get("ca_bundle") or "").strip()
        self.verify = ca if ca else bool(cfg.get("ssl_verify", True))
        if self.verify is False:
            try:
                import urllib3
                urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
            except Exception:
                pass
        self.retries = int(cfg.get("max_retries", 6))
        rpm = float(cfg.get("requests_per_minute", 0) or 0)
        self.gap = 60.0 / rpm if rpm > 0 else 0.0     # minimum spacing between requests (all threads together)
        self._lock = threading.Lock()
        self._next_ok = 0.0                            # no request before this time (pacing + rate-limit cool-down)

    def _wait_turn(self):
        with self._lock:
            now = time.monotonic()
            at = max(now, self._next_ok)
            self._next_ok = at + self.gap
        if at > now:
            time.sleep(at - now)

    def _cool_down(self, seconds: float):
        """After HTTP 429/503 every thread pauses, not just the one that was refused."""
        with self._lock:
            self._next_ok = max(self._next_ok, time.monotonic() + seconds)

    @staticmethod
    def _retry_after(r, attempt: int) -> float:
        wait = None
        h = r.headers.get("Retry-After")
        if h:
            try:
                wait = float(h)
            except ValueError:
                pass
        if wait is None:
            m = re.search(r"retry in ([\d.]+)\s*s|retryDelay\"?\s*:\s*\"([\d.]+)s", r.text or "", re.I)
            if m:
                wait = float(m.group(1) or m.group(2))
        if wait is None:
            wait = min(5 * 2 ** attempt, 90)
        return min(wait, 120) + random.uniform(0, 2)

    def chat(self, system: str, user: str) -> str:
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
        }
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        last = None
        for attempt in range(self.retries + 1):
            try:
                self._wait_turn()
                r = requests.post(self.url, headers=headers, json=payload, timeout=self.timeout, verify=self.verify)
                if r.status_code in (429, 500, 502, 503, 504):
                    last = f"HTTP {r.status_code}"
                    if attempt < self.retries:
                        w = self._retry_after(r, attempt)
                        self._cool_down(w)
                        time.sleep(w)
                    continue
                if r.status_code >= 400:
                    msg = r.text[:300]
                    try:
                        j = r.json()
                        j = j[0] if isinstance(j, list) and j else j
                        msg = str(j.get("error", {}).get("message", msg))[:400]
                    except Exception:
                        pass
                    exc = LLMFatal if r.status_code in (400, 401, 403, 404) and "quota" not in msg.lower() else LLMError
                    raise exc(f"HTTP {r.status_code}: {msg}")
                return r.json()["choices"][0]["message"]["content"] or ""
            except requests.exceptions.SSLError as e:
                raise LLMError("SSL certificate check failed (" + str(e)[-160:] + "). The server uses a certificate your computer "
                               "does not trust (typical for company gateways). In the LLM Settings tab untick 'Verify SSL "
                               "certificate' or give the path of your company's CA file (.pem).")
            except (requests.Timeout, requests.ConnectionError) as e:
                last = str(e)
                if attempt < self.retries:
                    time.sleep(min(5 * 2 ** attempt, 60))
        raise LLMError(f"LLM request failed after retries: {last}")


def parse_score(text: str, max_score: float):
    """Pull {"score": n, "feedback": "..."} out of an LLM answer. Returns (score, feedback)."""
    score, fb = None, ""
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            d = json.loads(m.group(0))
            score = float(d.get("score"))
            fb = str(d.get("feedback", ""))
        except Exception:
            score = None
    if score is None:
        m = re.search(r'"?score"?\s*[:=]\s*(-?\d+(?:\.\d+)?)', text, re.I)
        if m:
            score = float(m.group(1))
    if score is None:
        raise LLMError(f"Could not read a score from LLM answer: {text[:200]!r}")
    score = max(0.0, min(float(max_score), score))
    return int(round(score)), fb
