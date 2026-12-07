"""Call a language model from the command line and get text back.

The only route available on this phone is OpenCode's own provider
configuration, so a model call is ``opencode run -m <model> <prompt>``.  The
prompt is passed on stdin-free argv, the answer is taken from stdout, and the
JSON the model was asked for is extracted by :func:`nndec.render.parse_calls`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from typing import Dict, List, Optional

DEFAULT_MODEL = "opencode/deepseek-v4.1-flash-free"


def opencode_available() -> bool:
    return shutil.which("opencode") is not None


def list_models() -> List[str]:
    try:
        out = subprocess.run(["opencode", "models"], capture_output=True, text=True, timeout=60)
        return [line.strip() for line in out.stdout.splitlines() if line.strip()]
    except Exception:
        return []


def call_model(prompt: str, model: str = DEFAULT_MODEL, timeout: int = 600, cwd: Optional[str] = None) -> Dict:
    """Send a prompt to a model and return the raw answer plus timing."""
    if not opencode_available():
        return {"ok": False, "error": "opencode CLI not found", "text": "", "seconds": 0.0}
    env = dict(os.environ)
    # keep the nested run from touching the phone's opencode state
    env.setdefault("OPENCODE_DISABLE_AUTOUPDATE", "1")
    started = time.time()
    try:
        proc = subprocess.run(
            ["opencode", "run", "--pure", "-m", model, prompt],
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=cwd,
            env=env,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"timeout after {timeout}s", "text": "", "seconds": time.time() - started}
    elapsed = time.time() - started
    return {
        "ok": proc.returncode == 0,
        "returncode": proc.returncode,
        "text": proc.stdout,
        "stderr": proc.stderr[-2000:] if proc.stderr else "",
        "seconds": elapsed,
        "model": model,
    }


def call_model_json(prompt: str, model: str = DEFAULT_MODEL, timeout: int = 600,
                    cwd: Optional[str] = None, retries: int = 2) -> Dict:
    """Call a model and parse the JSON it was asked for.

    A failed parse is retried with the error appended to the prompt, because
    the usual failure is a truncated or over-long answer rather than a refusal.
    """
    from .render import _extract_json

    attempts: List[Dict] = []
    current = prompt
    for attempt in range(retries + 1):
        raw = call_model(current, model=model, timeout=timeout, cwd=cwd)
        raw["attempt"] = attempt
        obj = _extract_json(raw.get("text", ""))
        raw["parsed"] = obj is not None
        attempts.append(raw)
        if obj is not None:
            raw["all_attempts"] = attempts
            return raw
        if not raw.get("ok"):
            break
        current = prompt + "\n\nYour previous answer could not be parsed as JSON. Answer with the JSON object only."
    raw = attempts[-1]
    raw["all_attempts"] = attempts
    return raw
