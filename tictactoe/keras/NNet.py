from NeuralNet import KerasNNetWrapper
from utils import dotdict

from .TicTacToeNNet import TicTacToeNNet as onnet

args = dotdict({
    'lr': 0.001,
    'dropout': 0.3,
    'epochs': 10,
    'batch_size': 64,
    'cuda': False,
    'num_channels': 512,
})


class NNetWrapper(KerasNNetWrapper):
    def __init__(self, game):
        super().__init__(game, onnet, args)
