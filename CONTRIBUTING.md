# Contributing a New Game

Use the built-in scaffold to create a new game package:

```bash
azg new-game my_game
```

## Game Rules Checklist

Before opening a PR, verify that your `Game` subclass satisfies every invariant below:

- [ ] **NumPy 2.x compatible:** `stringRepresentation(board)` uses `board.tobytes()` (never `tostring()`) and standard Python `int`/`float` dtypes (never `np.int`).
- [ ] **No `sys.path` hacks:** import `Game` and `NeuralNet` as top-level modules via `pip install -e .`.
- [ ] **Zero-sum terminal scoring:** `getGameEnded(board, player)` returns:
  - `0` while unfinished
  - `+1` if `player` won, `-1` if `player` lost
  - `1e-4` for a draw (for **both** players — never `-1` or `-1 * player`)
- [ ] **Canonical form round-trip:** for symmetric games, `getCanonicalForm(getCanonicalForm(board, -1), -1)` equals `board`. For asymmetric games (like Tafl), explicitly encode side-to-move as an input plane.
- [ ] **Legal-move consistency:** `getValidMoves(board, 1)` returns a binary vector of length `getActionSize()` with at least one legal move whenever `getGameEnded(board, 1) == 0`.
- [ ] **Symmetry invariants:** every `(sym_board, sym_pi)` returned by `getSymmetries(board, pi)` preserves `sum(sym_pi) == sum(pi)` and maps legal moves of `board` to legal moves of `sym_board`.
- [ ] **Deterministic tests:** register the game in `test_all_games.py` and verify:
  ```bash
  python -m unittest test_all_games.py -v
  ```
