import numpy as np

from NeuralNet import KerasNNetWrapper
from utils import dotdict

from .DotsAndBoxesNNet import DotsAndBoxesNNet as onnet

args = dotdict({
    'lr': 0.001,
    'dropout': 0.3,
    'epochs': 10,
    'batch_size': 64,
    'cuda': True,
    'num_channels': 512,
})


def normalize_score(board):
    p1_score = board[:, 0, -1]
    p2_score = board[:, 1, -1]
    score = p1_score - p2_score

    n = board.shape[-1] - 1
    max_score = n ** 2
    min_score = -max_score

    normalized_score = ((score - max_score) / (min_score - max_score)) * (0 - 1) + 1
    board[:, 0, -1] = normalized_score
    board[:, 1, -1] = 0


class NNetWrapper(KerasNNetWrapper):
    def __init__(self, game):
        super().__init__(game, onnet, args)

    def _prepare_boards(self, boards):
        arr = np.asarray(boards, dtype=np.float32).copy()
        normalize_score(arr)
        return arr
