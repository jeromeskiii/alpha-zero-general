# Double-Tap

Two independent live checks that the operator-facing harness can process a
fresh task end to end and return the exact expected text.

Each tap submits a unique nonce to `opencode run` in its own session, with its
own output directory, and verifies that the final response text equals that
nonce. The second tap additionally proves run isolation: run A's nonce must not
appear anywhere in run B's response text.

## Requirements

- `opencode` on `PATH` with a configured provider and working credentials.
- `python3` (3.9+).
- Runs are written under `--out` / `$DOUBLE_TAP_OUT` (default: `double-tap/runs/`).

## Usage

```sh
python3 double-tap/double_tap.py [--repo PATH] [--out PATH] [-m PROVIDER/MODEL] [--standalone [b|both]] [--strict | --no-strict] [--keep-sessions]
```

- `--repo` sets the working directory passed to `opencode run` (defaults to the
  repository containing `double-tap/`).
- `--out` sets the artifact root directory (defaults to `$DOUBLE_TAP_OUT` if
  set, otherwise `double-tap/runs/`). Prefer an external `--out` /
  `$DOUBLE_TAP_OUT` path outside the repo when running in CI or clean checkouts.
- `-m`, `--model` pins the `provider/model[#variant]` for both runs (defaults
  to the configured OpenCode model).
- `--standalone [b|both]` passes `--standalone` (private OpenCode server) to
  run `b` or `both` runs (omitting the value selects `both`).
- `--strict` / `--no-strict` controls whether non-empty `stderr` is a failure
  instead of a warning (default: `--no-strict`).
- `--keep-sessions` keeps the created OpenCode sessions in OpenCode's local
  database after exporting `session_export.json` (by default, sessions are
  deleted via `opencode session delete` after export to avoid unbounded DB
  growth).

Exit codes:
- `0` (`VERIFIED`): preflight and all checks passed.
- `1` (`FAILED`): at least one check failed; `summary.json` lists `failures: [{run, criterion, detail}]`.
- `2` (`BLOCKED`): preflight failed before running; `summary.json` records `blocked_reasons`.

## What is checked

Preflight:

- `opencode` is on `PATH`, `opencode run --help` supports `--format json`, `--archived`, `--model` (and `--standalone` if requested), and `opencode session export --help` (plus `opencode session delete --help` unless `--keep-sessions`) succeeds
- a pinned model is resolved (from `-m`/`--model` or OpenCode config) and listed by `opencode models`
- the target provider is authenticated (`opencode auth list` or provider env var)

Per run:

- exit code `0` within the 60 second limit
- no malformed JSON event lines (offending lines are saved to `bad_lines.txt`)
- the run's own `--session` is present and no top-level foreign session appears
- a terminal `step_finish` with reason `stop`
- the joined `part.text` of `type: "text"` events, trimmed, equals the nonce
- server-side provenance via `opencode session export <session>`: `info.outcome == "succeeded"` and `info.title` matches the run's `--title` correlation ID
- `stderr`: non-empty `stderr` is recorded in `warnings` (or `failures` under `--strict`)

Across runs: distinct nonces (`nonce_a != nonce_b`) and run B's response text contains no nonce A (checked against both `final_text` and all response segments). Runs execute sequentially (`A` then `B`) with no automatic retries.

Run IDs, nonces, correlation IDs (`--title`), session IDs and output paths are
independent. Nonces are not placed in run IDs or filenames.

## Output

```text
runs/double-tap-<timestamp>-<suffix>/
  a/{events.jsonl,stderr.log,session_export.json,meta.json[,bad_lines.txt]}
  b/{events.jsonl,stderr.log,session_export.json,meta.json[,bad_lines.txt]}
  summary.json
```

`events.jsonl` is the raw `--format json` stream. `session_export.json` holds
the server-side `opencode session export` record. `bad_lines.txt` is written
when malformed JSON lines occur. `meta.json` records the command, prompt,
nonce, session, timing, parsed text segments, server provenance, and match
result. `summary.json` holds the verdict, `failures`, and `warnings`; `runs/`
is gitignored.
