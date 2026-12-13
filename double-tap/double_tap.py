#!/usr/bin/env python3
"""Double-Tap: two isolated live `opencode run` submissions."""

import json
import os
import secrets
import string
import subprocess
import sys
import time
from pathlib import Path

REPO = Path("/Volumes/Extreme SSD/Gitclones/alpha-zero-general")
BASE = REPO / "double-tap" / "runs" / (
    "double-tap-" + time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(4)
)
BASE.mkdir(parents=True, exist_ok=True)

ALPHABET = string.ascii_uppercase + string.digits


def make_nonce():
    return "".join(secrets.choice(ALPHABET) for _ in range(24))


def run_agent(label):
    run_id = f"run{label}-" + secrets.token_hex(4)
    nonce = make_nonce()
    session = f"ses-{run_id}"
    corr = f"corr-{run_id}"
    out_dir = BASE / label
    out_dir.mkdir()
    stdout_path = out_dir / "events.jsonl"
    stderr_path = out_dir / "stderr.log"
    prompt = f"Return exactly this token and nothing else: {nonce}"

    cmd = [
        "timeout", "60", "opencode", "run",
        "--session", session,
        "--title", corr,
        "--format", "json",
        "--archived",
        "--auto",
        prompt,
    ]
    start = time.monotonic()
    with open(stdout_path, "wb") as out, open(stderr_path, "wb") as err:
        proc = subprocess.run(cmd, cwd=REPO, stdout=out, stderr=err)
    elapsed = time.monotonic() - start

    events, bad_lines = [], []
    for line in stdout_path.read_text(errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            bad_lines.append(line)

    text_segments, session_ids, finishes = [], set(), []
    for event in events:
        sid = event.get("sessionID")
        if sid:
            session_ids.add(sid)
        if event.get("type") == "text":
            text_segments.append(event.get("part", {}).get("text", ""))
        if event.get("type") == "step_finish":
            finishes.append(event.get("part", {}).get("reason"))

    final_text = "".join(text_segments)
    meta = {
        "label": label,
        "run_id": run_id,
        "nonce": nonce,
        "session": session,
        "correlation_id": corr,
        "prompt": prompt,
        "cmd": cmd,
        "exit_code": proc.returncode,
        "elapsed_s": round(elapsed, 3),
        "stdout": str(stdout_path),
        "stderr": str(stderr_path),
        "event_count": len(events),
        "bad_json_lines": len(bad_lines),
        "session_ids": sorted(session_ids),
        "finish_reasons": finishes,
        "text_segments": text_segments,
        "final_text": final_text,
        "final_trimmed": final_text.strip(),
        "match": final_text.strip() == nonce,
        "session_bound": session_ids == {session},
        "timeout_ok": proc.returncode != 124 and elapsed < 60,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


a = run_agent("a")
b = run_agent("b")

# Run B must not leak run A's nonce in any response-text segment.
b_nonce_a_in_segments = [s for s in b["text_segments"] if a["nonce"] in s]
b_nonce_a_in_final = a["nonce"] in b["final_text"]

def ok(run):
    return (
        run["exit_code"] == 0
        and run["timeout_ok"]
        and run["bad_json_lines"] == 0
        and run["session_bound"]
        and run["final_trimmed"] == run["nonce"]
        and "stop" in run["finish_reasons"]
    )

summary = {
    "artifacts": str(BASE),
    "run_a": {k: a[k] for k in (
        "run_id", "nonce", "session", "exit_code", "elapsed_s",
        "session_bound", "event_count", "finish_reasons", "final_trimmed", "match",
    )},
    "run_b": {k: b[k] for k in (
        "run_id", "nonce", "session", "exit_code", "elapsed_s",
        "session_bound", "event_count", "finish_reasons", "final_trimmed", "match",
    )},
    "run_b_contains_nonce_a": b_nonce_a_in_final,
    "run_b_nonce_a_segments": b_nonce_a_in_segments,
    "run_a_ok": ok(a),
    "run_b_ok": ok(b),
}
summary["verdict"] = "VERIFIED" if ok(a) and ok(b) and not b_nonce_a_in_final else "FAILED"
(BASE / "summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
sys.exit(0 if summary["verdict"] == "VERIFIED" else 1)
