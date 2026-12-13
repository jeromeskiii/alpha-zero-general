#!/usr/bin/env python3
"""Unified CLI for alpha-zero-general (`azg`)."""

import argparse
import importlib
import json
import logging
import re
import sys
from pathlib import Path

import coloredlogs

from Coach import Coach
from utils import dotdict, seed_everything

log = logging.getLogger(__name__)

GAME_REGISTRY = {
    "othello": {
        "game": ("othello.OthelloGame", "OthelloGame", (6,)),
        "pytorch": ("othello.pytorch.NNet", "NNetWrapper"),
        "keras": ("othello.keras.NNet", "NNetWrapper"),
    },
    "tictactoe": {
        "game": ("tictactoe.TicTacToeGame", "TicTacToeGame", ()),
        "keras": ("tictactoe.keras.NNet", "NNetWrapper"),
    },
    "tictactoe_3d": {
        "game": ("tictactoe_3d.TicTacToeGame", "TicTacToeGame", (3,)),
        "keras": ("tictactoe_3d.keras.NNet", "NNetWrapper"),
    },
    "connect4": {
        "game": ("connect4.Connect4Game", "Connect4Game", (6,)),
        "keras": ("connect4.keras.NNet", "NNetWrapper"),
    },
    "gobang": {
        "game": ("gobang.GobangGame", "GobangGame", ()),
        "keras": ("gobang.keras.NNet", "NNetWrapper"),
    },
    "tafl": {
        "game": ("tafl.TaflGame", "TaflGame", ("Brandubh",)),
        "pytorch": ("tafl.pytorch.NNet", "NNetWrapper"),
        "keras": ("tafl.keras.NNet", "NNetWrapper"),
    },
    "rts": {
        "game": ("rts.RTSGame", "RTSGame", ()),
        "keras": ("rts.keras.NNet", "NNetWrapper"),
    },
    "dotsandboxes": {
        "game": ("dotsandboxes.DotsAndBoxesGame", "DotsAndBoxesGame", (3,)),
        "keras": ("dotsandboxes.keras.NNet", "NNetWrapper"),
    },
}

DEFAULT_TRAIN_ARGS = {
    "numIters": 1000,
    "numEps": 100,
    "tempThreshold": 15,
    "updateThreshold": 0.6,
    "wilsonThreshold": 0.5,
    "wilsonZ": 1.96,
    "arenaOpeningPlies": 2,
    "maxlenOfQueue": 200000,
    "numMCTSSims": 25,
    "mctsBatchSize": 8,
    "mctsMaxCacheSize": 50000,
    "dirichletAlpha": 0.3,
    "dirichletEpsilon": 0.25,
    "arenaCompare": 40,
    "cpuct": 1.0,
    "checkpoint": "./temp/",
    "load_model": False,
    "load_folder_file": ("./temp/", "best.pth.tar"),
    "numItersForTrainExamplesHistory": 20,
    "seed": None,
}


def load_config(path):
    """Load a JSON or YAML training config file into a dict."""
    p = Path(path)
    text = p.read_text()
    if p.suffix.lower() == ".json":
        return json.loads(text)
    try:
        import yaml
        data = yaml.safe_load(text)
        return data if isinstance(data, dict) else {}
    except ImportError:
        # ponytail: minimal flat key: value YAML fallback when PyYAML is not installed;
        # nested YAML structures require `pip install alpha-zero-general[yaml]`.
        out = {}
        for raw_line in text.splitlines():
            line = raw_line.split("#", 1)[0].strip()
            if not line or ":" not in line:
                continue
            key, val = [s.strip() for s in line.split(":", 1)]
            if val.lower() in ("true", "false"):
                out[key] = val.lower() == "true"
            elif val.lower() in ("null", "none", "~"):
                out[key] = None
            else:
                try:
                    out[key] = int(val)
                except ValueError:
                    try:
                        out[key] = float(val)
                    except ValueError:
                        out[key] = val.strip("\"'")
        return out


def _cmd_train(cli_args):
    entry = GAME_REGISTRY[cli_args.game]
    backend = cli_args.backend
    if backend is None:
        backend = "pytorch" if "pytorch" in entry else "keras"
    if backend not in entry:
        raise SystemExit(
            f"Game {cli_args.game!r} does not have a {backend!r} backend "
            f"(available: {[k for k in entry if k != 'game']})"
        )

    cfg = dict(DEFAULT_TRAIN_ARGS)
    if cli_args.config:
        cfg.update(load_config(cli_args.config))
    if cli_args.seed is not None:
        cfg["seed"] = cli_args.seed
    args = dotdict(cfg)

    rng = seed_everything(args.seed)

    game_mod, game_cls, game_init_args = entry["game"]
    g = getattr(importlib.import_module(game_mod), game_cls)(*game_init_args)

    nnet_mod, nnet_cls = entry[backend]
    cls = getattr(importlib.import_module(nnet_mod), nnet_cls)
    nnet = cls(g, rng=rng) if backend == "pytorch" else cls(g)

    if args.load_model:
        nnet.load_checkpoint(args.load_folder_file[0], args.load_folder_file[1])

    coach = Coach(g, nnet, args, rng=rng)
    if args.load_model:
        coach.loadTrainExamples()
    coach.learn()
    return 0


def _scaffold_game(name, target_dir):
    if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
        raise ValueError(f"Game name must be lowercase snake_case: {name!r}")
    class_name = "".join(part.capitalize() for part in name.split("_")) + "Game"
    pkg_dir = Path(target_dir) / name
    pkg_dir.mkdir(parents=True, exist_ok=True)
    (pkg_dir / "__init__.py").write_text("")
    game_file = pkg_dir / f"{class_name}.py"
    game_file.write_text(
        f'''import numpy as np
from Game import Game


class {class_name}(Game):
    """Minimal scaffold for {name}. Replace stub rules before training."""

    def __init__(self, n=3):
        self.n = n

    def getInitBoard(self):
        return np.zeros((self.n, self.n), dtype=int)

    def getBoardSize(self):
        return (self.n, self.n)

    def getActionSize(self):
        return self.n * self.n

    def getNextState(self, board, player, action):
        b = np.copy(board)
        b[action // self.n, action % self.n] = player
        return b, -player

    def getValidMoves(self, board, player):
        return (board.ravel() == 0).astype(int)

    def getGameEnded(self, board, player):
        # Return 0 if unfinished, +1 if player won, -1 if player lost, 1e-4 on draw.
        if np.any(board == 0):
            return 0
        return 1e-4

    def getCanonicalForm(self, board, player):
        return player * board

    def getSymmetries(self, board, pi):
        pi_board = np.reshape(pi, (self.n, self.n))
        syms = []
        for i in range(1, 5):
            for flip in (False, True):
                b = np.rot90(board, i)
                p = np.rot90(pi_board, i)
                if flip:
                    b = np.fliplr(b)
                    p = np.fliplr(p)
                syms.append((b, list(p.ravel())))
        return syms

    def stringRepresentation(self, board):
        return board.tobytes()
'''
    )
    return game_file


def _cmd_new_game(cli_args):
    game_file = _scaffold_game(cli_args.name, cli_args.dir)
    print(f"Created game scaffold: {game_file}")
    print("Next: implement your rules and run the checklist in CONTRIBUTING.md.")
    return 0


def build_parser():
    parser = argparse.ArgumentParser(prog="azg", description="AlphaZero General CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Train an AlphaZero agent for a game")
    p_train.add_argument("--game", required=True, choices=sorted(GAME_REGISTRY))
    p_train.add_argument("--backend", choices=("pytorch", "keras"), default=None)
    p_train.add_argument("--config", default=None, help="Optional YAML or JSON config file")
    p_train.add_argument("--seed", type=int, default=None, help="Random seed")
    p_train.set_defaults(func=_cmd_train)

    p_new = sub.add_parser("new-game", help="Scaffold a new game package")
    p_new.add_argument("name", help="Lowercase snake_case game name (e.g. hex_mini)")
    p_new.add_argument("--dir", default=".", help="Parent directory for the new package")
    p_new.set_defaults(func=_cmd_new_game)

    return parser


def main(argv=None):
    coloredlogs.install(level="INFO")
    parser = build_parser()
    cli_args = parser.parse_args(argv)
    return cli_args.func(cli_args)


if __name__ == "__main__":
    sys.exit(main())
