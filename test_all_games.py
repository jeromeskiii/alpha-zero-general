""""

    This is a Regression Test Suite to automatically test all combinations of games and ML frameworks. Each test
    plays two quick games using an untrained neural network (randomly initialized) against a random player.

    Backend tests automatically skip if PyTorch or TensorFlow/Keras is not installed.

     [ Games ]      Pytorch      Keras
      -----------   -------      -----
    - Othello        [Yes]       [Yes]
    - TicTacToe                  [Yes]
    - TicTacToe3D                [Yes]
    - Connect4                   [Yes]
    - Gobang                     [Yes]
    - Tafl           [Yes]       [Yes]
    - Rts                        [Yes]
    - DotsAndBoxes               [Yes]
    - Santorini     (logic only)
"""

import importlib.util
import unittest

import numpy as np

import Arena
from MCTS import MCTS
from utils import dotdict

from othello.OthelloGame import OthelloGame
from othello.OthelloPlayers import RandomPlayer
from tictactoe.TicTacToeGame import TicTacToeGame
from tictactoe_3d.TicTacToeGame import TicTacToeGame as TicTacToe3DGame
from connect4.Connect4Game import Connect4Game
from gobang.GobangGame import GobangGame
from tafl.TaflGame import TaflGame
from rts.RTSGame import RTSGame
from dotsandboxes.DotsAndBoxesGame import DotsAndBoxesGame
from santorini.SantoriniGame import SantoriniGame

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_TF = importlib.util.find_spec("tensorflow") is not None


class TestAllGames(unittest.TestCase):

    @staticmethod
    def execute_game_test(game, neural_net):
        rp = RandomPlayer(game).play

        args = dotdict({'numMCTSSims': 25, 'cpuct': 1.0})
        mcts = MCTS(game, neural_net(game), args)
        n1p = lambda x: np.argmax(mcts.getActionProb(x, temp=0))

        arena = Arena.Arena(n1p, rp, game)
        print(arena.playGames(2, verbose=False))

    def test_all_games_numpy_compatibility(self):
        games = [
            OthelloGame(6),
            TicTacToeGame(),
            TicTacToe3DGame(3),
            Connect4Game(5),
            GobangGame(),
            TaflGame(5),
            RTSGame(),
            DotsAndBoxesGame(3),
            SantoriniGame(),
        ]
        for game in games:
            with self.subTest(game=type(game).__name__):
                board = game.getInitBoard()
                rep = game.stringRepresentation(board)
                self.assertIsNotNone(rep)
                valids = game.getValidMoves(board, 1)
                valid_actions = np.flatnonzero(valids)
                self.assertGreater(len(valid_actions), 0)
                next_board, next_player = game.getNextState(board, 1, int(valid_actions[0]))
                _ = game.getGameEnded(next_board, next_player)
                _ = game.getCanonicalForm(next_board, next_player)
                pi = np.ones(game.getActionSize()) / game.getActionSize()
                self.assertGreater(len(game.getSymmetries(board, pi)), 0)

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
    def test_othello_pytorch(self):
        from othello.pytorch.NNet import NNetWrapper as OthelloPytorchNNet
        self.execute_game_test(OthelloGame(6), OthelloPytorchNNet)

    @unittest.skipUnless(HAS_TF, "TensorFlow/Keras not installed")
    def test_othello_keras(self):
        from othello.keras.NNet import NNetWrapper as OthelloKerasNNet
        self.execute_game_test(OthelloGame(6), OthelloKerasNNet)

    @unittest.skipUnless(HAS_TF, "TensorFlow/Keras not installed")
    def test_tictactoe_keras(self):
        from tictactoe.keras.NNet import NNetWrapper as TicTacToeKerasNNet
        self.execute_game_test(TicTacToeGame(), TicTacToeKerasNNet)

    @unittest.skipUnless(HAS_TF, "TensorFlow/Keras not installed")
    def test_tictactoe3d_keras(self):
        from tictactoe_3d.keras.NNet import NNetWrapper as TicTacToe3DKerasNNet
        self.execute_game_test(TicTacToe3DGame(3), TicTacToe3DKerasNNet)

    @unittest.skipUnless(HAS_TF, "TensorFlow/Keras not installed")
    def test_gobang_keras(self):
        from gobang.keras.NNet import NNetWrapper as GobangKerasNNet
        self.execute_game_test(GobangGame(), GobangKerasNNet)

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
    def test_tafl_pytorch(self):
        from tafl.pytorch.NNet import NNetWrapper as TaflPytorchNNet
        self.execute_game_test(TaflGame(5), TaflPytorchNNet)

    @unittest.skipUnless(HAS_TF, "TensorFlow/Keras not installed")
    def test_tafl_keras(self):
        from tafl.keras.NNet import NNetWrapper as TaflKerasNNet
        self.execute_game_test(TaflGame(5), TaflKerasNNet)

    @unittest.skipUnless(HAS_TF, "TensorFlow/Keras not installed")
    def test_connect4_keras(self):
        from connect4.keras.NNet import NNetWrapper as Connect4KerasNNet
        self.execute_game_test(Connect4Game(5), Connect4KerasNNet)

    @unittest.skipUnless(HAS_TF, "TensorFlow/Keras not installed")
    def test_rts_keras(self):
        from rts.keras.NNet import NNetWrapper as RTSKerasNNet
        self.execute_game_test(RTSGame(), RTSKerasNNet)

    @unittest.skipUnless(HAS_TF, "TensorFlow/Keras not installed")
    def test_dotsandboxes_keras(self):
        from dotsandboxes.keras.NNet import NNetWrapper as DotsAndBoxesKerasNNet
        self.execute_game_test(DotsAndBoxesGame(3), DotsAndBoxesKerasNNet)

    def test_draw_scoring_convention(self):
        # Othello: tied full board must return 1e-4 for both players, never -1
        othello = OthelloGame(4)
        tied_othello = np.array([
            [1, -1, 1, -1],
            [-1, 1, -1, 1],
            [1, -1, 1, -1],
            [-1, 1, -1, 1],
        ])
        self.assertAlmostEqual(othello.getGameEnded(tied_othello, 1), 1e-4)
        self.assertAlmostEqual(othello.getGameEnded(tied_othello, -1), 1e-4)

        # DotsAndBoxes: tied finished board must return 1e-4 for both players
        dab = DotsAndBoxesGame(2)
        tied_dab = np.ones((2 * 2 + 1, 2 + 1), dtype=int)
        tied_dab[0, -1] = 2
        tied_dab[1, -1] = 2
        self.assertAlmostEqual(dab.getGameEnded(tied_dab, 1), 1e-4)
        self.assertAlmostEqual(dab.getGameEnded(tied_dab, -1), 1e-4)

        # Gobang: win must be relative to player, draw must be 1e-4
        gobang = GobangGame(n=5, nir=3)
        b_win = np.zeros((5, 5), dtype=int)
        b_win[0, 0:3] = -1
        self.assertEqual(gobang.getGameEnded(b_win, -1), 1)
        self.assertEqual(gobang.getGameEnded(b_win, 1), -1)

    def test_arena_paired_games_and_wilson_gate(self):
        self.assertLess(Arena.wilson_lower_bound(24, 40), 0.5)
        self.assertGreaterEqual(Arena.wilson_lower_bound(27, 40), 0.5)
        self.assertEqual(Arena.wilson_lower_bound(0, 0), 0.0)

        game = TicTacToeGame()
        p1 = RandomPlayer(game).play
        p2 = RandomPlayer(game).play
        arena = Arena.Arena(p1, p2, game, rng=np.random.default_rng(7))
        w1, w2, d = arena.playGames(3, verbose=False, opening_plies=2)
        # ceil(3/2) = 2 pairs = 4 games; player slots restored after playGames
        self.assertEqual(w1 + w2 + d, 4)
        self.assertIs(arena.player1, p1)
        self.assertIs(arena.player2, p2)

    def test_coach_load_train_examples_non_interactive(self):
        import tempfile
        from unittest import mock
        from Coach import Coach

        class DummyNet:
            def __init__(self, game):
                self.action_size = game.getActionSize()
            def predict(self, board):
                return np.ones(self.action_size) / self.action_size, 0.0

        game = TicTacToeGame()
        with tempfile.TemporaryDirectory() as tmpdir:
            cargs = dotdict({'load_folder_file': (tmpdir, 'missing.pth.tar'), 'cpuct': 1.0, 'numMCTSSims': 2})
            coach = Coach(game, DummyNet(game), cargs, rng=np.random.default_rng(0))
            with mock.patch('builtins.input', side_effect=AssertionError("input() must not be called")):
                coach.loadTrainExamples()
            self.assertFalse(coach.skipFirstSelfPlay)

    def test_seeded_arena_reproducibility(self):
        game = TicTacToeGame()
        def make_seeded_player(seed):
            prng = np.random.default_rng(seed)
            def play(board):
                valids = np.flatnonzero(game.getValidMoves(board, 1))
                return int(prng.choice(valids))
            return play

        a1 = Arena.Arena(make_seeded_player(1), make_seeded_player(2), game, rng=np.random.default_rng(99))
        a2 = Arena.Arena(make_seeded_player(1), make_seeded_player(2), game, rng=np.random.default_rng(99))
        self.assertEqual(a1.playGames(6, opening_plies=2), a2.playGames(6, opening_plies=2))

    def test_tafl_side_to_move_plane_and_symmetries(self):
        game = TaflGame("Brandubh")
        board = game.getInitBoard()
        planes0 = board.getPlanes()
        self.assertEqual(planes0.shape, (2, game.n, game.n))
        self.assertTrue(np.all(planes0[1] == 1))

        valids = game.getValidMoves(board, 1)
        syms = game.getSymmetries(board, valids)
        self.assertEqual(len(syms), 8)
        for sym_b, sym_pi in syms:
            expected_valids = game.getValidMoves(sym_b, 1)
            np.testing.assert_array_equal(np.asarray(sym_pi, dtype=int), expected_valids)

        first_action = int(np.flatnonzero(valids)[0])
        board1, player1 = game.getNextState(board, 1, first_action)
        self.assertEqual(player1, -1)
        self.assertTrue(np.all(board1.getPlanes()[1] == -1))

    def test_mcts_batched_dirichlet_and_bounded_caches(self):
        game = TicTacToeGame()
        batch_sizes = []

        class SpyNet:
            def __init__(self):
                self.n_actions = game.getActionSize()
            def predict(self, board):
                return np.ones(self.n_actions) / self.n_actions, 0.0
            def predict_batch(self, boards):
                batch_sizes.append(len(boards))
                pis = [np.ones(self.n_actions) / self.n_actions for _ in boards]
                vs = [0.0 for _ in boards]
                return pis, vs

        margs = dotdict({
            'numMCTSSims': 20,
            'cpuct': 1.0,
            'mctsBatchSize': 4,
            'mctsMaxCacheSize': 5,
            'dirichletAlpha': 0.3,
            'dirichletEpsilon': 0.25,
        })
        mcts = MCTS(game, SpyNet(), margs, rng=np.random.default_rng(42))
        board = game.getInitBoard()
        probs = mcts.getActionProb(board, temp=1, add_root_noise=True)
        self.assertAlmostEqual(sum(probs), 1.0, places=5)
        self.assertTrue(any(bs > 1 for bs in batch_sizes), f"expected batched calls, got {batch_sizes}")
        self.assertLessEqual(len(mcts.Ps), 5)
        self.assertLessEqual(len(mcts.Es), 5)
        self.assertLessEqual(len(mcts.Vs), 5)

        # Verify Dirichlet noise actually perturbed the uniform root prior
        mcts2 = MCTS(game, SpyNet(), dotdict({'numMCTSSims': 1, 'cpuct': 1.0}), rng=np.random.default_rng(42))
        mcts2.getActionProb(board, temp=1, add_root_noise=True)
        root_key = mcts2._state_key(board)
        root_p = mcts2.Ps[root_key]
        legal = np.flatnonzero(game.getValidMoves(board, 1))
        self.assertGreater(np.std(root_p[legal]), 0.0)

    def test_coach_sharded_examples_roundtrip(self):
        import json
        import os
        import tempfile
        from Coach import Coach

        class DummyNet:
            def __init__(self, game):
                self.action_size = game.getActionSize()
            def predict(self, board):
                return np.ones(self.action_size) / self.action_size, 0.0

        game = TicTacToeGame()
        with tempfile.TemporaryDirectory() as tmpdir:
            cargs = dotdict({
                'checkpoint': tmpdir,
                'load_folder_file': (tmpdir, 'best.pth.tar'),
                'numItersForTrainExamplesHistory': 2,
                'cpuct': 1.0,
                'numMCTSSims': 2,
            })
            coach = Coach(game, DummyNet(game), cargs, rng=np.random.default_rng(0))
            for idx in range(3):
                coach.trainExamplesHistory.append([(f"b{idx}", [1.0], 1.0)])
                coach.saveTrainExamples(idx)

            with open(os.path.join(tmpdir, "examples_index.json"), "r") as f:
                index = json.load(f)
            self.assertEqual(index["shards"], ["iter_000001.examples", "iter_000002.examples"])

            coach2 = Coach(game, DummyNet(game), cargs, rng=np.random.default_rng(0))
            coach2.loadTrainExamples()
            self.assertTrue(coach2.skipFirstSelfPlay)
            self.assertEqual(len(coach2.trainExamplesHistory), 2)
            self.assertEqual(coach2.trainExamplesHistory[0][0][0], "b1")
            self.assertEqual(coach2.trainExamplesHistory[1][0][0], "b2")

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
    def test_pytorch_in_memory_snapshot_and_predict_batch(self):
        import torch
        from othello.pytorch.NNet import NNetWrapper as OthelloPytorchNNet

        game = OthelloGame(6)
        nnet = OthelloPytorchNNet(game, rng=np.random.default_rng(0))
        b0 = game.getInitBoard()
        b1, _ = game.getNextState(b0, 1, int(np.flatnonzero(game.getValidMoves(b0, 1))[0]))

        p0, v0 = nnet.predict(b0)
        p1, v1 = nnet.predict(b1)
        pis, vs = nnet.predict_batch([b0, b1])
        self.assertEqual(pis.shape, (2, game.getActionSize()))
        self.assertEqual(vs.shape, (2,))
        np.testing.assert_allclose(pis[0], p0, atol=1e-5)
        np.testing.assert_allclose(pis[1], p1, atol=1e-5)
        np.testing.assert_allclose(vs[0], float(np.asarray(v0).reshape(-1)[0]), atol=1e-5)

        snap = nnet.get_weights_snapshot()
        self.assertIsNotNone(snap)
        with torch.no_grad():
            for param in nnet.nnet.parameters():
                param.zero_()
        nnet.load_weights_snapshot(snap)
        p0_after, _ = nnet.predict(b0)
        np.testing.assert_allclose(p0_after, p0, atol=1e-6)

    def test_all_games_rules_invariants(self):
        rng = np.random.default_rng(123)
        symmetric_games = [
            ("othello", OthelloGame(6), 4),
            ("tictactoe", TicTacToeGame(), 9),
            ("tictactoe_3d", TicTacToe3DGame(3), 27),
            ("connect4", Connect4Game(5), 7),
            ("gobang", GobangGame(n=5, nir=3), 25),
            ("dotsandboxes", DotsAndBoxesGame(2), 12),
            ("santorini", SantoriniGame(), None),
        ]
        for name, game, expected_init_moves in symmetric_games:
            with self.subTest(game=name):
                board = game.getInitBoard()
                valids = game.getValidMoves(board, 1)
                self.assertEqual(len(valids), game.getActionSize())
                if expected_init_moves is not None:
                    self.assertEqual(int(np.sum(valids)), expected_init_moves)
                else:
                    self.assertGreater(int(np.sum(valids)), 0)

                # Canonical form round-trip for symmetric games
                if name != "santorini":
                    c1 = game.getCanonicalForm(board, -1)
                    c2 = game.getCanonicalForm(c1, -1)
                    np.testing.assert_array_equal(c2, board)

                # Symmetry preserves policy mass and action length
                pi = valids / float(np.sum(valids))
                syms = game.getSymmetries(board, pi)
                self.assertGreater(len(syms), 0)
                for sym_b, sym_pi in syms:
                    self.assertEqual(len(sym_pi), game.getActionSize())
                    self.assertAlmostEqual(float(np.sum(sym_pi)), 1.0, places=5)

                # Random playout reaches a valid terminal state
                b, player = board, 1
                ended = 0
                for _ in range(300):
                    ended = game.getGameEnded(b, player)
                    if ended != 0:
                        break
                    legal = np.flatnonzero(game.getValidMoves(game.getCanonicalForm(b, player), 1))
                    self.assertGreater(len(legal), 0)
                    b, player = game.getNextState(b, player, int(rng.choice(legal)))
                self.assertNotEqual(ended, 0)
                self.assertGreaterEqual(ended, -1.0)
                self.assertLessEqual(ended, 1.0)

    def test_azg_cli_config_and_new_game_scaffold(self):
        import importlib.util
        import tempfile
        from pathlib import Path
        import azg_cli

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            yaml_path = tmp / "cfg.yaml"
            yaml_path.write_text("numIters: 5\nseed: 42\nload_model: false\ncpuct: 1.5\n")
            parsed = azg_cli.load_config(yaml_path)
            self.assertEqual(parsed, {"numIters": 5, "seed": 42, "load_model": False, "cpuct": 1.5})

            rc = azg_cli.main(["new-game", "demo_mini", "--dir", str(tmp)])
            self.assertEqual(rc, 0)
            game_file = tmp / "demo_mini" / "DemoMiniGame.py"
            self.assertTrue(game_file.is_file())

            spec = importlib.util.spec_from_file_location("demo_mini_mod", game_file)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            g = mod.DemoMiniGame(3)
            b = g.getInitBoard()
            self.assertEqual(int(np.sum(g.getValidMoves(b, 1))), 9)
            self.assertIsInstance(g.stringRepresentation(b), bytes)
            self.assertEqual(len(g.getSymmetries(b, np.ones(9) / 9)), 8)


if __name__ == '__main__':
    unittest.main()
