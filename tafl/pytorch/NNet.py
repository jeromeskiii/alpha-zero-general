import torch

from NeuralNet import PyTorchNNetWrapper
from utils import dotdict

from .TaflNNet import TaflNNet as onnet

args = dotdict({
    'lr': 0.001,
    'dropout': 0.3,
    'epochs': 10,
    'batch_size': 64,
    'cuda': torch.cuda.is_available(),
    'num_channels': 512,
})


class NNetWrapper(PyTorchNNetWrapper):
    def __init__(self, game, rng=None):
        board_x, board_y = game.getBoardSize()
        super().__init__(game, onnet, args, input_shape=(2, board_x, board_y), rng=rng)
