"""Small shared Gemini request gate for the local, single-process demo."""
import os
import threading
import time


class LocalGeminiThrottle(RuntimeError):
    def __init__(self, wait_seconds):
        self.wait_seconds = max(1, int(wait_seconds + .999))
        super().__init__(f"Gemini request pacing is active; retry in {self.wait_seconds} seconds")


class GeminiRateGate:
    def __init__(self, interval_seconds=None, max_wait_seconds=15):
        # Default to at most four requests per minute in this one-process demo.
        # The project's actual RPM, TPM and daily limits must be checked in AI Studio.
        self.interval = float(interval_seconds if interval_seconds is not None else
                              os.environ.get("FRAUDSHIELD_GEMINI_INTERVAL_SEC", "15"))
        self.max_wait = max_wait_seconds
        self.next_at = 0.0
        self.lock = threading.Lock()

    def acquire(self):
        deadline = time.monotonic() + self.max_wait
        while True:
            with self.lock:
                now = time.monotonic()
                wait = max(0.0, self.next_at - now)
                if not wait:
                    self.next_at = now + self.interval
                    return
                if now + wait > deadline:
                    raise LocalGeminiThrottle(wait)
            time.sleep(wait)

    def cooldown(self, seconds):
        with self.lock:
            self.next_at = max(self.next_at, time.monotonic() + max(1, seconds))


GATE = GeminiRateGate()
