from NeuralNet import KerasNNetWrapper
from utils import dotdict

from .Connect4NNet import Connect4NNet as onnet

args = dotdict({
    'lr': 0.001,
    'dropout': 0.3,
    'epochs': 10,
    'batch_size': 64,
    'cuda': True,
    'num_channels': 128,
    'num_residual_layers': 20,
})


class NNetWrapper(KerasNNetWrapper):
    def __init__(self, game):
        super().__init__(game, onnet, args)
