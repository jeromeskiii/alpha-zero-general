# Double-Tap

Two independent live checks that the operator-facing harness can process a
fresh task end to end and return the exact expected text.

Each tap submits a unique nonce to `opencode run` in its own session, with its
own output directory, and verifies that the final response text equals that
nonce. The second tap additionally proves run isolation: run A's nonce must not
appear anywhere in run B's response text.

## Requirements

- `opencode` on `PATH` with a configured provider and working credentials.
- `timeout` (coreutils) and `python3`.
- Run from this repository; runs are written under `double-tap/runs/`.

## Usage

```sh
python3 double-tap/double_tap.py
```

Exit code `0` means both taps passed; `1` means at least one check failed and
`summary.json` names the failing criterion.

## What is checked

Per run:

- exit code `0` within the 60 second limit
- no malformed JSON event lines
- every event is bound to the run's own `--session`
- a terminal `step_finish` with reason `stop`
- the joined `part.text` of `type: "text"` events, trimmed, equals the nonce

Across runs: run B's response text contains no nonce A.

Run IDs, nonces, correlation IDs (`--title`), session IDs and output paths are
independent. Nonces are not placed in run IDs or filenames.

## Output

```text
runs/double-tap-<timestamp>-<suffix>/
  a/{events.jsonl,stderr.log,meta.json}
  b/{events.jsonl,stderr.log,meta.json}
  summary.json
```

`events.jsonl` is the raw `--format json` stream. `meta.json` records the
command, prompt, nonce, session, timing, parsed text segments and match result.
`summary.json` holds the verdict; `runs/` is gitignored.
