#!/usr/bin/env python3
"""Subprocess fault-injection and unit tests for double-tap/double_tap.py."""

import json
import os
import stat
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

DOUBLE_TAP_DIR = Path(__file__).resolve().parent
SCRIPT = DOUBLE_TAP_DIR / "double_tap.py"
if str(DOUBLE_TAP_DIR) not in sys.path:
    sys.path.insert(0, str(DOUBLE_TAP_DIR))

import double_tap  # noqa: E402


FAKE_OPENCODE_SCRIPT = textwrap.dedent(
    """\
    #!/usr/bin/env python3
    import json
    import os
    import sys
    import time
    from pathlib import Path

    mode = os.environ.get("FAKE_OC_MODE", "ok")
    state_dir = Path(os.environ["FAKE_OC_STATE"])
    args = sys.argv[1:]

    if args == ["--version"]:
        print("opencode v0.0.0-test")
        sys.exit(0)

    if args == ["run", "--help"]:
        if mode == "missing_flag":
            print("USAGE: opencode run [--model MODEL]")
        else:
            print("USAGE: opencode run [--format json] [--archived] [--model MODEL] [--standalone]")
        sys.exit(0)

    if args == ["session", "export", "--help"]:
        print("USAGE: opencode session export <session>")
        sys.exit(0)

    if args == ["session", "delete", "--help"]:
        print("USAGE: opencode session delete <session>")
        sys.exit(0)

    if args == ["debug", "config"]:
        print(json.dumps([
            {
                "type": "document",
                "info": {
                    "model": {"providerID": "testprov", "model": "test-model"},
                    "providers": {"testprov": {"name": "TestProv"}},
                },
            }
        ]))
        sys.exit(0)

    if args == ["models"]:
        print("testprov/test-model")
        sys.exit(0)

    if args == ["auth", "list"]:
        if mode == "no_auth":
            print("No credentials stored")
        else:
            print("TestProv   API key   stored")
        sys.exit(0)

    if len(args) >= 2 and args[0] == "session" and args[1] == "export":
        sid = args[-1]
        rec_path = state_dir / f"{sid}.json"
        if not rec_path.is_file():
            sys.stderr.write(f"session {sid} not found\\n")
            sys.exit(1)
        rec = json.loads(rec_path.read_text())
        outcome = "failed" if mode == "bad_outcome" else "succeeded"
        title = "wrong-title" if mode == "bad_title" else rec["title"]
        model_info = (
            {"providerID": "otherprov", "id": "fallback-model"}
            if mode == "bad_model"
            else {"providerID": "testprov", "id": "test-model"}
        )
        print(json.dumps({
            "info": {
                "id": sid,
                "outcome": outcome,
                "title": title,
                "model": model_info,
            },
            "messages": rec["messages"],
        }))
        sys.exit(0)

    if len(args) >= 2 and args[0] == "session" and args[1] == "delete":
        sid = args[-1]
        rec_path = state_dir / f"{sid}.json"
        if rec_path.is_file():
            rec_path.unlink()
            print(f"Session {sid} deleted")
            sys.exit(0)
        sys.stderr.write(f"session {sid} not found\\n")
        sys.exit(1)

    if args and args[0] == "run":
        sid = args[args.index("--session") + 1]
        title = args[args.index("--title") + 1]
        prompt = args[-1]
        nonce = prompt.rsplit(": ", 1)[-1]
        is_b = sid.startswith("ses-runb-")

        if mode == "timeout":
            time.sleep(2.0)
            sys.exit(0)

        if mode == "stderr":
            sys.stderr.write("simulated stderr warning\\n")

        first_nonce_path = state_dir / "first_nonce.txt"
        if not is_b:
            first_nonce_path.write_text(nonce)
        nonce_a = first_nonce_path.read_text() if first_nonce_path.is_file() else ""

        events = []
        messages = [{"id": "msg_1", "type": "assistant"}]

        if mode == "bad_json":
            print("NOT_VALID_JSON_LINE_1")
            events.append({"type": "text", "sessionID": sid, "part": {"messageID": "msg_1", "text": nonce}})
        elif mode == "foreign_session":
            events.append({"type": "text", "sessionID": sid, "part": {"messageID": "msg_1", "text": nonce}})
            events.append({"type": "step_start", "sessionID": "ses-foreign-top"})
        elif mode == "child_session":
            events.append({"type": "text", "sessionID": sid, "part": {"messageID": "msg_1", "text": nonce}})
            events.append({"type": "text", "sessionID": "ses-child-1", "parentSessionID": sid, "part": {"messageID": "msg_c", "text": "subagent work"}})
        elif mode == "preamble":
            messages.append({"id": "msg_2", "type": "assistant"})
            events.append({"type": "text", "sessionID": sid, "part": {"messageID": "msg_1", "text": "Sure: "}})
            events.append({"type": "text", "sessionID": sid, "part": {"messageID": "msg_2", "text": nonce}})
        elif mode == "leak_b" and is_b:
            events.append({"type": "text", "sessionID": sid, "part": {"messageID": "msg_1", "text": f"{nonce} {nonce_a}"}})
        elif mode == "punctuated_nonce":
            events.append({"type": "text", "sessionID": sid, "part": {"messageID": "msg_1", "text": f"`{nonce}`."}})
        else:
            events.append({"type": "text", "sessionID": sid, "part": {"messageID": "msg_1", "text": nonce}})

        events.append({"type": "step_finish", "sessionID": sid, "part": {"messageID": messages[-1]["id"], "reason": "stop"}})
        for ev in events:
            print(json.dumps(ev))

        (state_dir / f"{sid}.json").write_text(json.dumps({"title": title, "messages": messages}))
        sys.exit(0)

    sys.stderr.write(f"unexpected fake opencode args: {args}\\n")
    sys.exit(1)
    """
)


class DoubleTapFaultInjectionTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.bin_dir = self.tmp_dir / "bin"
        self.bin_dir.mkdir()
        self.state_dir = self.tmp_dir / "state"
        self.state_dir.mkdir()
        self.out_dir = self.tmp_dir / "out"
        self.out_dir.mkdir()

        self.fake_bin = self.bin_dir / "opencode"
        self.fake_bin.write_text(FAKE_OPENCODE_SCRIPT)
        self.fake_bin.chmod(self.fake_bin.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    def tearDown(self):
        self._tmp.cleanup()

    def _run_cli(self, extra_args=None, mode="ok", include_fake_bin=True, extra_env=None):
        env = os.environ.copy()
        env["FAKE_OC_MODE"] = mode
        env["FAKE_OC_STATE"] = str(self.state_dir)
        if include_fake_bin:
            env["PATH"] = f"{self.bin_dir}{os.pathsep}{env.get('PATH', '')}"
        else:
            env["PATH"] = str(self.tmp_dir / "empty_bin")
        if extra_env:
            env.update(extra_env)

        cmd = [sys.executable, str(SCRIPT), "--out", str(self.out_dir)]
        if extra_args:
            cmd.extend(extra_args)
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=30)
        summary = json.loads(proc.stdout) if proc.stdout.strip().startswith("{") else None
        return proc, summary

    def test_happy_path_and_session_pruning(self):
        proc, summary = self._run_cli(["--standalone", "b", "--strict"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(summary["verdict"], "VERIFIED")
        self.assertEqual(summary["opencode_version"], "opencode v0.0.0-test")
        self.assertEqual(summary["standalone"], "b")
        self.assertFalse(summary["run_a"]["standalone"])
        self.assertTrue(summary["run_b"]["standalone"])
        self.assertTrue(summary["run_a"]["session_deleted"])
        self.assertTrue(summary["run_b"]["session_deleted"])
        self.assertEqual(list(self.state_dir.glob("ses-*.json")), [])
        self.assertEqual(summary["failures"], [])
        self.assertEqual(summary["warnings"], [])

    def test_keep_sessions_preserves_db_records(self):
        proc, summary = self._run_cli(["--keep-sessions"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertFalse(summary["run_a"]["session_deleted"])
        self.assertFalse(summary["run_b"]["session_deleted"])
        self.assertEqual(len(list(self.state_dir.glob("ses-*.json"))), 2)

    def test_blocked_when_opencode_missing(self):
        proc, summary = self._run_cli(include_fake_bin=False)
        self.assertEqual(proc.returncode, 2)
        self.assertEqual(summary["verdict"], "BLOCKED")
        self.assertIn("opencode binary not found on PATH", summary["blocked_reasons"])
        self.assertIsNone(summary["artifacts"])
        self.assertEqual(list(self.out_dir.iterdir()), [])

    def test_blocked_when_flags_missing_or_unauthenticated(self):
        proc_flag, sum_flag = self._run_cli(mode="missing_flag")
        self.assertEqual(proc_flag.returncode, 2)
        self.assertEqual(sum_flag["verdict"], "BLOCKED")
        self.assertTrue(any("--format json" in r for r in sum_flag["blocked_reasons"]))

        proc_auth, sum_auth = self._run_cli(mode="no_auth")
        self.assertEqual(proc_auth.returncode, 2)
        self.assertEqual(sum_auth["verdict"], "BLOCKED")
        self.assertTrue(any("no authenticated" in r for r in sum_auth["blocked_reasons"]))

    def test_malformed_json_writes_bad_lines_txt(self):
        proc, summary = self._run_cli(mode="bad_json")
        self.assertEqual(proc.returncode, 1)
        self.assertEqual(summary["verdict"], "FAILED")
        criteria = {f["criterion"] for f in summary["failures"]}
        self.assertIn("bad_json_lines", criteria)
        bad_lines_file = Path(summary["artifacts"]) / "a" / "bad_lines.txt"
        self.assertTrue(bad_lines_file.is_file())
        self.assertEqual(bad_lines_file.read_text(), "NOT_VALID_JSON_LINE_1\n")

    def test_stderr_warning_vs_strict_failure(self):
        proc_warn, sum_warn = self._run_cli(["--no-strict"], mode="stderr")
        self.assertEqual(proc_warn.returncode, 0)
        self.assertEqual(sum_warn["verdict"], "VERIFIED")
        self.assertEqual(len(sum_warn["warnings"]), 2)
        self.assertEqual(sum_warn["warnings"][0]["warning"], "stderr_nonempty")

        proc_strict, sum_strict = self._run_cli(["--strict"], mode="stderr")
        self.assertEqual(proc_strict.returncode, 1)
        self.assertEqual(sum_strict["verdict"], "FAILED")
        self.assertIn("stderr_nonempty", {f["criterion"] for f in sum_strict["failures"]})

    def test_server_provenance_outcome_and_title_failures(self):
        proc_out, sum_out = self._run_cli(mode="bad_outcome")
        self.assertEqual(proc_out.returncode, 1)
        self.assertIn("session_outcome", {f["criterion"] for f in sum_out["failures"]})

        proc_title, sum_title = self._run_cli(mode="bad_title")
        self.assertEqual(proc_title.returncode, 1)
        self.assertIn("session_title", {f["criterion"] for f in sum_title["failures"]})

        proc_model, sum_model = self._run_cli(mode="bad_model")
        self.assertEqual(proc_model.returncode, 1)
        self.assertIn("session_model", {f["criterion"] for f in sum_model["failures"]})
        self.assertEqual(sum_model["run_a"]["server_model"], "otherprov/fallback-model")

    def test_normalized_nonce_accepts_backticks_and_trailing_period(self):
        proc, summary = self._run_cli(mode="punctuated_nonce")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(summary["verdict"], "VERIFIED")
        self.assertTrue(summary["run_a"]["match"])
        self.assertTrue(summary["run_b"]["match"])

    def test_cli_timeout_flag_and_meta_persisted_before_delete(self):
        proc, summary = self._run_cli(["--timeout", "0.3"], mode="timeout")
        self.assertEqual(proc.returncode, 1)
        self.assertEqual(summary["verdict"], "FAILED")
        self.assertEqual(summary["timeout_s"], 0.3)
        self.assertEqual(summary["run_a"]["exit_code"], 124)
        self.assertIn("timeout", {f["criterion"] for f in summary["failures"]})

        with mock.patch.dict(
            os.environ,
            {
                "FAKE_OC_MODE": "ok",
                "FAKE_OC_STATE": str(self.state_dir),
                "PATH": f"{self.bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
            },
        ), mock.patch.object(double_tap, "delete_session", side_effect=RuntimeError("delete hung")):
            rc = double_tap.main(["--out", str(self.out_dir)])
        self.assertEqual(rc, 1)
        run_dirs = sorted(self.out_dir.glob("double-tap-*"))
        meta_a_path = run_dirs[-1] / "a" / "meta.json"
        self.assertTrue(meta_a_path.is_file())
        meta_a = json.loads(meta_a_path.read_text())
        self.assertTrue(meta_a["match"])
        self.assertEqual(meta_a["server_model"], "testprov/test-model")

    def test_child_session_allowed_and_foreign_session_rejected(self):
        proc_child, sum_child = self._run_cli(mode="child_session")
        self.assertEqual(proc_child.returncode, 0)
        self.assertEqual(sum_child["verdict"], "VERIFIED")
        meta_a = json.loads((Path(sum_child["artifacts"]) / "a" / "meta.json").read_text())
        self.assertEqual(meta_a["child_session_ids"], ["ses-child-1"])

        proc_foreign, sum_foreign = self._run_cli(mode="foreign_session")
        self.assertEqual(proc_foreign.returncode, 1)
        self.assertIn("session_bound", {f["criterion"] for f in sum_foreign["failures"]})

    def test_preamble_recorded_in_text_by_message_and_fails_strict_join(self):
        proc, summary = self._run_cli(mode="preamble")
        self.assertEqual(proc.returncode, 1)
        self.assertIn("nonce_match", {f["criterion"] for f in summary["failures"]})
        meta_a = json.loads((Path(summary["artifacts"]) / "a" / "meta.json").read_text())
        self.assertEqual(meta_a["last_assistant_message_id"], "msg_2")
        self.assertEqual(meta_a["last_message_trimmed"], meta_a["nonce"])
        self.assertEqual(meta_a["text_by_message"]["msg_1"]["trimmed"], "Sure:")

    def test_nonce_leak_in_run_b_gates_both_final_and_segments(self):
        proc, summary = self._run_cli(mode="leak_b")
        self.assertEqual(proc.returncode, 1)
        criteria = {f["criterion"] for f in summary["failures"]}
        self.assertIn("no_nonce_a_in_b", criteria)
        self.assertIn("no_nonce_a_in_b_segments", criteria)

    def test_real_subprocess_timeout_maps_to_exit_124(self):
        env_patch = {
            "FAKE_OC_MODE": "timeout",
            "FAKE_OC_STATE": str(self.state_dir),
            "PATH": f"{self.bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
        }
        with mock.patch.dict(os.environ, env_patch), \
             mock.patch.object(double_tap, "TIMEOUT_S", 0.3):
            rc = double_tap.main(["--out", str(self.out_dir)])
        self.assertEqual(rc, 1)
        summaries = sorted(self.out_dir.glob("double-tap-*/summary.json"))
        summary = json.loads(summaries[-1].read_text())
        self.assertEqual(summary["verdict"], "FAILED")
        self.assertEqual(summary["run_a"]["exit_code"], 124)
        self.assertTrue(summary["run_a"]["timed_out"])
        self.assertIn("timeout", {f["criterion"] for f in summary["failures"]})

    def test_try_finally_writes_summary_on_midrun_crash(self):
        with mock.patch.object(double_tap, "preflight", return_value={"ok": True, "model": "testprov/test-model"}), \
             mock.patch.object(double_tap, "run_agent", side_effect=RuntimeError("boom")):
            rc = double_tap.main(["--out", str(self.out_dir)])
        self.assertEqual(rc, 1)
        summary = json.loads(next(self.out_dir.glob("double-tap-*/summary.json")).read_text())
        self.assertEqual(summary["verdict"], "FAILED")
        self.assertEqual(summary["failures"][0]["criterion"], "harness_error")
        self.assertIn("RuntimeError: boom", summary["error"])

    def test_distinct_nonces_and_alphabet_hygiene(self):
        self.assertEqual(len(double_tap.ALPHABET), 32)
        for ch in "01IO":
            self.assertNotIn(ch, double_tap.ALPHABET)

        with mock.patch.dict(
            os.environ,
            {
                "FAKE_OC_MODE": "ok",
                "FAKE_OC_STATE": str(self.state_dir),
                "PATH": f"{self.bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
            },
        ), mock.patch.object(double_tap, "make_nonce", return_value="ABCDEFGHJKLMNPQRSTUVWXYZ"):
            rc = double_tap.main(["--out", str(self.out_dir)])
        self.assertEqual(rc, 1)
        summary = json.loads(next(self.out_dir.glob("double-tap-*/summary.json")).read_text())
        self.assertFalse(summary["distinct_nonces"])
        self.assertIn("distinct_nonces", {f["criterion"] for f in summary["failures"]})

    def test_out_precedence_with_env_var(self):
        env_dir = self.tmp_dir / "env_out"
        env_dir.mkdir()
        with mock.patch.dict(os.environ, {"DOUBLE_TAP_OUT": str(env_dir)}):
            self.assertEqual(double_tap.parse_args([]).out, env_dir.resolve())
            self.assertEqual(
                double_tap.parse_args(["--out", str(self.out_dir)]).out,
                self.out_dir.resolve(),
            )


if __name__ == "__main__":
    unittest.main()
