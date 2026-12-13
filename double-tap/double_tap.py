#!/usr/bin/env python3
"""Double-Tap: two isolated live `opencode run` submissions."""

import argparse
import json
import os
import re
import secrets
import shutil
import string
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RUNS_DIR = Path(__file__).resolve().parent / "runs"
TIMEOUT_S = 60
PREFLIGHT_TIMEOUT_S = 15

# Exclude visually ambiguous O/0 and I/1 from nonces.
ALPHABET = "".join(
    c for c in (string.ascii_uppercase + string.digits) if c not in "01IO"
)


def make_nonce():
    return "".join(secrets.choice(ALPHABET) for _ in range(24))


def parse_args(argv=None):
    env_out = os.environ.get("DOUBLE_TAP_OUT")
    default_out = Path(env_out) if env_out else RUNS_DIR

    parser = argparse.ArgumentParser(
        description="Double-Tap: two isolated live `opencode run` submissions."
    )
    parser.add_argument(
        "--repo",
        type=Path,
        default=REPO,
        help=f"Repository working directory for `opencode run` (default: {REPO})",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=default_out,
        help=f"Directory where run artifact folders are written (env: DOUBLE_TAP_OUT, default: {RUNS_DIR})",
    )
    parser.add_argument(
        "-m",
        "--model",
        default=None,
        help="Pin provider/model[#variant] for both runs (defaults to configured model)",
    )
    parser.add_argument(
        "--standalone",
        nargs="?",
        const="both",
        default="none",
        choices=("none", "b", "both"),
        help="Run with a private OpenCode server (--standalone) for 'b' or 'both' (flag without value means 'both')",
    )
    parser.add_argument(
        "--strict",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Fail the verdict if either run writes non-empty stderr",
    )
    parser.add_argument(
        "--keep-sessions",
        action="store_true",
        help="Keep OpenCode sessions in the local DB after exporting (default: delete after export)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help=f"Per-run timeout in seconds (default: {TIMEOUT_S})",
    )
    args = parser.parse_args(argv)
    if args.timeout is not None and args.timeout <= 0:
        parser.error("--timeout must be positive")
    args.repo = args.repo.resolve()
    if not args.repo.is_dir():
        parser.error(f"--repo does not exist or is not a directory: {args.repo}")
    args.out = args.out.resolve()
    if args.out.exists() and not args.out.is_dir():
        parser.error(f"--out exists and is not a directory: {args.out}")
    return args


def _normalize(text):
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def _run_probe(cmd, cwd):
    try:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=PREFLIGHT_TIMEOUT_S,
        )
        return proc.returncode, proc.stdout, proc.stderr, None
    except subprocess.TimeoutExpired:
        return 124, "", "", f"{' '.join(cmd)} timed out after {PREFLIGHT_TIMEOUT_S}s"
    except OSError as exc:
        return None, "", "", f"{' '.join(cmd)} failed: {exc}"


def _load_opencode_config(repo):
    rc, stdout, stderr, err = _run_probe(["opencode", "debug", "config"], repo)
    if err:
        return None, {}, err
    if rc != 0:
        detail = (stderr or stdout).strip()
        return None, {}, f"opencode debug config exited {rc}: {detail}"
    try:
        docs = json.loads(stdout)
    except json.JSONDecodeError as exc:
        return None, {}, f"opencode debug config returned invalid JSON: {exc}"

    configured_model = None
    providers = {}
    for entry in docs if isinstance(docs, list) else []:
        if entry.get("type") != "document":
            continue
        info = entry.get("info") or {}
        providers.update(info.get("providers") or {})
        raw_model = info.get("model")
        if isinstance(raw_model, dict):
            pid = raw_model.get("providerID")
            mid = raw_model.get("model")
            if pid and mid:
                configured_model = f"{pid}/{mid}"
        elif isinstance(raw_model, str) and raw_model.strip():
            configured_model = raw_model.strip()
    return configured_model, providers, None


def _provider_authenticated(provider_id, providers, auth_lines):
    provider_cfg = providers.get(provider_id) or {}
    if any(os.environ.get(var) for var in (provider_cfg.get("env") or [])):
        return True
    if provider_id == "ollama":
        return True

    candidates = {_normalize(provider_id)}
    base_id = provider_id.split("-", 1)[0]
    if base_id:
        candidates.add(_normalize(base_id))
    if provider_cfg.get("name"):
        candidates.add(_normalize(provider_cfg["name"]))
    candidates.discard("")

    norm_lines = [_normalize(line) for line in auth_lines]
    return any(cand in line for line in norm_lines for cand in candidates)


def preflight(repo, requested_model=None, standalone="none", keep_sessions=False):
    errors = []
    opencode_bin = shutil.which("opencode")
    if not opencode_bin:
        return {
            "ok": False,
            "opencode_bin": None,
            "model": requested_model,
            "model_source": "cli" if requested_model else None,
            "provider": None,
            "errors": ["opencode binary not found on PATH"],
        }

    rc, help_out, help_err, err = _run_probe(["opencode", "run", "--help"], repo)
    if err:
        errors.append(err)
    elif rc != 0:
        errors.append(f"opencode run --help exited {rc}: {(help_err or help_out).strip()}")
    else:
        help_text = f"{help_out}\n{help_err}"
        if "--format" not in help_text or "json" not in help_text:
            errors.append("opencode run does not advertise --format json")
        if "--archived" not in help_text:
            errors.append("opencode run does not advertise --archived")
        if "--model" not in help_text:
            errors.append("opencode run does not advertise --model")
        if standalone != "none" and "--standalone" not in help_text:
            errors.append("opencode run does not advertise --standalone")

    rc, exp_out, exp_err, err = _run_probe(["opencode", "session", "export", "--help"], repo)
    if err:
        errors.append(err)
    elif rc != 0:
        errors.append(f"opencode session export --help exited {rc}: {(exp_err or exp_out).strip()}")

    if not keep_sessions:
        rc, del_out, del_err, err = _run_probe(["opencode", "session", "delete", "--help"], repo)
        if err:
            errors.append(err)
        elif rc != 0:
            errors.append(f"opencode session delete --help exited {rc}: {(del_err or del_out).strip()}")

    configured_model, providers, cfg_err = _load_opencode_config(repo)
    if cfg_err and not requested_model:
        errors.append(cfg_err)

    pinned_model = requested_model or configured_model
    model_source = "cli" if requested_model else ("config" if configured_model else None)
    if not pinned_model:
        errors.append("no configured default model found; pass -m/--model")

    provider_id = None
    if pinned_model:
        if "/" not in pinned_model:
            errors.append(f"model {pinned_model!r} must be in provider/model format")
        else:
            provider_id, _ = pinned_model.split("/", 1)

    rc, models_out, models_err, err = _run_probe(["opencode", "models"], repo)
    if err:
        errors.append(err)
    elif rc != 0:
        errors.append(f"opencode models exited {rc}: {(models_err or models_out).strip()}")
    elif pinned_model and "/" in pinned_model:
        available = {line.strip() for line in models_out.splitlines() if line.strip()}
        model_id = pinned_model.split("#", 1)[0]
        if available and model_id not in available:
            errors.append(f"model {pinned_model!r} is not listed by 'opencode models'")

    rc, auth_out, auth_err, err = _run_probe(["opencode", "auth", "list"], repo)
    if err:
        errors.append(err)
    elif rc != 0:
        errors.append(f"opencode auth list exited {rc}: {(auth_err or auth_out).strip()}")
    else:
        auth_lines = [line.strip() for line in auth_out.splitlines() if line.strip()]
        if not auth_lines or (
            len(auth_lines) == 1 and "no credentials" in auth_lines[0].lower()
        ):
            errors.append("no authenticated OpenCode providers found")
        elif provider_id and not _provider_authenticated(provider_id, providers, auth_lines):
            errors.append(f"provider {provider_id!r} is not authenticated in 'opencode auth list'")

    return {
        "ok": not errors,
        "opencode_bin": opencode_bin,
        "model": pinned_model,
        "model_source": model_source,
        "provider": provider_id,
        "errors": errors,
    }


def analyze_sessions(events, session):
    session_ids = set()
    top_level_session_ids = set()
    child_session_ids = set()
    foreign_session_ids = set()

    for event in events:
        sid = event.get("sessionID")
        if not sid:
            continue
        session_ids.add(sid)
        parent_sid = event.get("parentSessionID")
        has_parent_id = bool(event.get("parentID"))
        if parent_sid is not None:
            is_descendant = parent_sid == session or parent_sid in child_session_ids
            if is_descendant and sid != session:
                child_session_ids.add(sid)
            else:
                top_level_session_ids.add(sid)
                if sid != session:
                    foreign_session_ids.add(sid)
        elif has_parent_id and sid != session:
            child_session_ids.add(sid)
        else:
            top_level_session_ids.add(sid)
            if sid != session:
                foreign_session_ids.add(sid)

    session_bound = (session in top_level_session_ids) and (not foreign_session_ids)
    return {
        "session_ids": sorted(session_ids),
        "top_level_session_ids": sorted(top_level_session_ids),
        "child_session_ids": sorted(child_session_ids),
        "foreign_session_ids": sorted(foreign_session_ids),
        "session_bound": session_bound,
    }


def export_session(session, repo, out_dir, standalone=False):
    cmd = ["opencode", "session", "export"]
    if standalone:
        cmd.append("--standalone")
    cmd.append(session)

    rc, stdout, stderr, err = _run_probe(cmd, repo)
    export_path = out_dir / "session_export.json"
    if err:
        return {
            "session_export": None,
            "session_export_error": err,
            "server_outcome": None,
            "server_title": None,
            "server_model": None,
        }
    if rc != 0:
        detail = (stderr or stdout).strip()
        return {
            "session_export": None,
            "session_export_error": f"opencode session export exited {rc}: {detail}",
            "server_outcome": None,
            "server_title": None,
            "server_model": None,
        }

    export_path.write_text(stdout)
    try:
        data = json.loads(stdout)
    except json.JSONDecodeError as exc:
        return {
            "session_export": str(export_path),
            "session_export_error": f"session export returned invalid JSON: {exc}",
            "server_outcome": None,
            "server_title": None,
            "server_model": None,
        }

    info = data.get("info") if isinstance(data, dict) else None
    if not isinstance(info, dict):
        return {
            "session_export": str(export_path),
            "session_export_error": "session export JSON missing 'info' object",
            "server_outcome": None,
            "server_title": None,
            "server_model": None,
        }

    raw_model = info.get("model")
    server_model = None
    if isinstance(raw_model, dict) and raw_model.get("providerID") and raw_model.get("id"):
        server_model = f"{raw_model['providerID']}/{raw_model['id']}"

    messages = data.get("messages") if isinstance(data.get("messages"), list) else []
    assistant_ids = [
        m.get("id") for m in messages if isinstance(m, dict) and m.get("type") == "assistant" and m.get("id")
    ]

    return {
        "session_export": str(export_path),
        "session_export_error": None,
        "server_outcome": info.get("outcome"),
        "server_title": info.get("title"),
        "server_model": server_model,
        "server_last_assistant_message_id": assistant_ids[-1] if assistant_ids else None,
    }


def _collect_provenance(repo):
    git_rc, git_out, _, git_err = _run_probe(["git", "rev-parse", "HEAD"], repo)
    git_commit = git_out.strip() if (not git_err and git_rc == 0 and git_out.strip()) else None

    oc_version = None
    if shutil.which("opencode"):
        oc_rc, oc_out, _, oc_err = _run_probe(["opencode", "--version"], repo)
        if not oc_err and oc_rc == 0 and oc_out.strip():
            oc_version = oc_out.strip().splitlines()[0]

    return {
        "git_commit": git_commit,
        "opencode_version": oc_version,
    }


def delete_session(session, repo, standalone=False):
    cmd = ["opencode", "session", "delete"]
    if standalone:
        cmd.append("--standalone")
    cmd.append(session)

    rc, stdout, stderr, err = _run_probe(cmd, repo)
    if err:
        return {"session_deleted": False, "session_delete_error": err}
    if rc != 0:
        detail = (stderr or stdout).strip()
        return {
            "session_deleted": False,
            "session_delete_error": f"opencode session delete exited {rc}: {detail}",
        }
    return {"session_deleted": True, "session_delete_error": None}


def run_agent(label, repo, base, model, standalone=False, keep_sessions=False, timeout_s=None):
    if timeout_s is None:
        timeout_s = TIMEOUT_S
    run_id = f"run{label}-" + secrets.token_hex(4)
    nonce = make_nonce()
    session = f"ses-{run_id}"
    corr = f"corr-{run_id}"
    out_dir = base / label
    out_dir.mkdir()
    stdout_path = out_dir / "events.jsonl"
    stderr_path = out_dir / "stderr.log"
    prompt = f"Return exactly this token and nothing else: {nonce}"

    cmd = [
        "opencode", "run",
        "--session", session,
        "--title", corr,
        "--model", model,
        "--format", "json",
        "--archived",
        "--auto",
    ]
    if standalone:
        cmd.append("--standalone")
    cmd.append(prompt)

    start = time.monotonic()
    timed_out = False
    with open(stdout_path, "wb") as out, open(stderr_path, "wb") as err:
        try:
            proc = subprocess.run(cmd, cwd=repo, stdout=out, stderr=err, timeout=timeout_s)
            exit_code = proc.returncode
        except subprocess.TimeoutExpired:
            timed_out = True
            exit_code = 124
    elapsed = time.monotonic() - start

    events, bad_lines = [], []
    for line in stdout_path.read_text(errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            bad_lines.append(line)

    bad_lines_path = None
    if bad_lines:
        bad_lines_path = out_dir / "bad_lines.txt"
        bad_lines_path.write_text("\n".join(bad_lines) + "\n")

    stderr_text = stderr_path.read_text(errors="replace")
    stderr_bytes = stderr_path.stat().st_size
    stderr_nonempty = bool(stderr_text.strip())

    session_info = analyze_sessions(events, session)
    provenance = export_session(session, repo, out_dir, standalone=standalone)
    cleanup = {"session_deleted": False, "session_delete_error": None}

    text_segments, all_text_segments, finishes = [], [], []
    message_segments = {}
    stream_last_message_id = None
    for event in events:
        sid = event.get("sessionID")
        etype = event.get("type")
        part = event.get("part") or {}
        mid = part.get("messageID") or event.get("messageID")
        if etype == "text":
            txt = part.get("text", "")
            all_text_segments.append(txt)
            if sid in (None, session):
                text_segments.append(txt)
                msg_key = mid or "<unknown>"
                message_segments.setdefault(msg_key, []).append(txt)
                if mid:
                    stream_last_message_id = mid
        if etype == "step_finish" and sid in (None, session):
            finishes.append(part.get("reason"))
            if mid:
                stream_last_message_id = mid

    text_by_message = {
        mid: {
            "segments": segs,
            "text": "".join(segs),
            "trimmed": "".join(segs).strip(),
        }
        for mid, segs in message_segments.items()
    }
    last_assistant_message_id = (
        provenance.get("server_last_assistant_message_id") or stream_last_message_id
    )
    last_message_trimmed = (
        text_by_message.get(last_assistant_message_id, {}).get("trimmed")
        if last_assistant_message_id
        else None
    )

    final_text = "".join(text_segments)
    meta = {
        "label": label,
        "run_id": run_id,
        "nonce": nonce,
        "session": session,
        "correlation_id": corr,
        "model": model,
        "standalone": standalone,
        "keep_sessions": keep_sessions,
        "prompt": prompt,
        "cmd": cmd,
        "exit_code": exit_code,
        "timed_out": timed_out,
        "elapsed_s": round(elapsed, 3),
        "stdout": str(stdout_path),
        "stderr": str(stderr_path),
        "stderr_bytes": stderr_bytes,
        "stderr_nonempty": stderr_nonempty,
        "stderr_preview": stderr_text.strip()[:500] if stderr_nonempty else "",
        "event_count": len(events),
        "bad_json_lines": len(bad_lines),
        "bad_lines_path": str(bad_lines_path) if bad_lines_path else None,
        **session_info,
        **provenance,
        **cleanup,
        "finish_reasons": finishes,
        "text_segments": text_segments,
        "all_text_segments": all_text_segments,
        "text_by_message": text_by_message,
        "last_assistant_message_id": last_assistant_message_id,
        "last_message_trimmed": last_message_trimmed,
        "final_text": final_text,
        "final_trimmed": final_text.strip(),
        "match": _normalize(final_text) == _normalize(nonce),
        "timeout_s": timeout_s,
        "timeout_ok": (not timed_out) and exit_code != 124 and elapsed < timeout_s,
    }
    meta_path = out_dir / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    if not keep_sessions:
        cleanup = delete_session(session, repo, standalone=standalone)
        meta.update(cleanup)
        meta_path.write_text(json.dumps(meta, indent=2))
    return meta


def check_run(run, strict=False):
    label = run["label"]
    failures = []

    def fail(criterion, detail):
        failures.append({"run": label, "criterion": criterion, "detail": detail})

    if not run["timeout_ok"]:
        limit = run.get("timeout_s", TIMEOUT_S)
        fail(
            "timeout",
            f"timed out after {limit}s (elapsed={run['elapsed_s']}s, exit_code={run['exit_code']})",
        )
    elif run["exit_code"] != 0:
        fail("exit_code", f"expected exit code 0, got {run['exit_code']}")

    if run["bad_json_lines"] > 0:
        fail(
            "bad_json_lines",
            f"{run['bad_json_lines']} malformed JSON line(s); see {run['bad_lines_path']}",
        )

    if not run["session_bound"]:
        if run["foreign_session_ids"]:
            detail = f"foreign top-level session(s): {run['foreign_session_ids']}"
        else:
            detail = (
                f"expected session {run['session']!r} missing from top-level events "
                f"(saw {run['top_level_session_ids']})"
            )
        fail("session_bound", detail)

    if "stop" not in run["finish_reasons"]:
        fail("finish_reason", f"expected 'stop' in finish_reasons, got {run['finish_reasons']}")

    if _normalize(run["final_trimmed"]) != _normalize(run["nonce"]):
        fail("nonce_match", f"expected {run['nonce']!r}, got {run['final_trimmed']!r}")

    if run["session_export_error"]:
        fail("session_export", run["session_export_error"])
    else:
        if run["server_outcome"] != "succeeded":
            fail(
                "session_outcome",
                f"expected server outcome 'succeeded', got {run['server_outcome']!r}",
            )
        if run["server_title"] != run["correlation_id"]:
            fail(
                "session_title",
                f"expected server title {run['correlation_id']!r}, got {run['server_title']!r}",
            )
        expected_model = run["model"].split("#", 1)[0] if run.get("model") else None
        if expected_model and run.get("server_model") != expected_model:
            fail(
                "session_model",
                f"expected server model {expected_model!r}, got {run.get('server_model')!r}",
            )

    if strict and run["stderr_nonempty"]:
        fail(
            "stderr_nonempty",
            f"non-empty stderr ({run['stderr_bytes']} bytes); see {run['stderr']}",
        )

    return failures


def ok(run, strict=False):
    return not check_run(run, strict=strict)


_SUMMARY_RUN_KEYS = (
    "run_id", "nonce", "session", "model", "standalone", "exit_code", "timed_out",
    "elapsed_s", "session_bound", "event_count", "bad_json_lines", "stderr_nonempty",
    "server_outcome", "server_title", "server_model", "session_deleted",
    "last_assistant_message_id", "finish_reasons", "final_trimmed", "match",
)


def _summarize_run(run):
    if run is None:
        return None
    return {k: run[k] for k in _SUMMARY_RUN_KEYS}


def main(argv=None):
    args = parse_args(argv)
    timeout_s = args.timeout if args.timeout is not None else TIMEOUT_S

    provenance = _collect_provenance(args.repo)
    pre = preflight(
        args.repo,
        args.model,
        standalone=args.standalone,
        keep_sessions=args.keep_sessions,
    )
    if not pre["ok"]:
        summary = {
            "repo": str(args.repo),
            **provenance,
            "model": pre["model"],
            "standalone": args.standalone,
            "strict": args.strict,
            "keep_sessions": args.keep_sessions,
            "timeout_s": timeout_s,
            "artifacts": None,
            "preflight": pre,
            "blocked_reasons": pre["errors"],
            "failures": [
                {"run": "preflight", "criterion": "preflight", "detail": err}
                for err in pre["errors"]
            ],
            "warnings": [],
            "verdict": "BLOCKED",
        }
        print(json.dumps(summary, indent=2))
        return 2

    base = args.out / (
        "double-tap-" + time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(4)
    )
    base.mkdir(parents=True, exist_ok=True)

    model = pre["model"]
    a = None
    b = None
    summary = None
    crash_error = None
    exit_code = 1

    try:
        a = run_agent(
            "a",
            args.repo,
            base,
            model,
            standalone=(args.standalone == "both"),
            keep_sessions=args.keep_sessions,
            timeout_s=timeout_s,
        )
        b = run_agent(
            "b",
            args.repo,
            base,
            model,
            standalone=(args.standalone in ("b", "both")),
            keep_sessions=args.keep_sessions,
            timeout_s=timeout_s,
        )

        distinct_nonces = a["nonce"] != b["nonce"]
        # Run B must not leak run A's nonce in final text or any response-text segment.
        b_nonce_a_in_segments = [s for s in b["all_text_segments"] if a["nonce"] in s]
        b_nonce_a_in_final = a["nonce"] in b["final_text"]

        failures_a = check_run(a, strict=args.strict)
        failures_b = check_run(b, strict=args.strict)
        failures = failures_a + failures_b
        if not distinct_nonces:
            failures.append({
                "run": "cross_run",
                "criterion": "distinct_nonces",
                "detail": f"run A and run B generated identical nonce {a['nonce']!r}",
            })
        if b_nonce_a_in_final:
            failures.append({
                "run": "b",
                "criterion": "no_nonce_a_in_b",
                "detail": f"run A nonce {a['nonce']!r} appeared in run B final_text",
            })
        if b_nonce_a_in_segments:
            failures.append({
                "run": "b",
                "criterion": "no_nonce_a_in_b_segments",
                "detail": (
                    f"run A nonce {a['nonce']!r} appeared in "
                    f"{len(b_nonce_a_in_segments)} response segment(s) of run B"
                ),
            })

        warnings = []
        for run in (a, b):
            if not args.strict and run["stderr_nonempty"]:
                warnings.append({
                    "run": run["label"],
                    "warning": "stderr_nonempty",
                    "detail": f"non-empty stderr ({run['stderr_bytes']} bytes); see {run['stderr']}",
                })
            if run["session_delete_error"]:
                warnings.append({
                    "run": run["label"],
                    "warning": "session_delete_failed",
                    "detail": run["session_delete_error"],
                })

        summary = {
            "repo": str(args.repo),
            **provenance,
            "model": model,
            "standalone": args.standalone,
            "strict": args.strict,
            "keep_sessions": args.keep_sessions,
            "timeout_s": timeout_s,
            "artifacts": str(base),
            "preflight": pre,
            "run_a": _summarize_run(a),
            "run_b": _summarize_run(b),
            "distinct_nonces": distinct_nonces,
            "run_b_contains_nonce_a": b_nonce_a_in_final,
            "run_b_nonce_a_segments": b_nonce_a_in_segments,
            "run_a_ok": not failures_a,
            "run_b_ok": not failures_b,
            "failures": failures,
            "warnings": warnings,
            "verdict": "VERIFIED" if not failures else "FAILED",
        }
        exit_code = 0 if summary["verdict"] == "VERIFIED" else 1
    except Exception as exc:
        crash_error = f"{type(exc).__name__}: {exc}"
        exit_code = 1
    finally:
        if summary is None:
            failures = []
            if a is not None:
                failures.extend(check_run(a, strict=args.strict))
            if b is not None:
                failures.extend(check_run(b, strict=args.strict))
            failures.append({
                "run": "b" if a is not None and b is None else ("a" if a is None else "harness"),
                "criterion": "harness_error",
                "detail": crash_error or "interrupted before completion",
            })
            summary = {
                "repo": str(args.repo),
                **provenance,
                "model": model,
                "standalone": args.standalone,
                "strict": args.strict,
                "keep_sessions": args.keep_sessions,
                "timeout_s": timeout_s,
                "artifacts": str(base),
                "preflight": pre,
                "run_a": _summarize_run(a),
                "run_b": _summarize_run(b),
                "run_a_ok": (not check_run(a, strict=args.strict)) if a is not None else False,
                "run_b_ok": (not check_run(b, strict=args.strict)) if b is not None else False,
                "error": crash_error or "interrupted before completion",
                "failures": failures,
                "warnings": [],
                "verdict": "FAILED",
            }
        (base / "summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
