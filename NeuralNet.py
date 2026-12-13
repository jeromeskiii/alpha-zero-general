import copy
import os

import numpy as np
from tqdm import tqdm

from utils import AverageMeter


class NeuralNet():
    """
    This class specifies the base NeuralNet class. To define your own neural
    network, subclass this class and implement the functions below. The neural
    network does not consider the current player, and instead only deals with
    the canonical form of the board.

    See othello/NNet.py for an example implementation.
    """

    def __init__(self, game):
        pass

    def train(self, examples):
        """
        This function trains the neural network with examples obtained from
        self-play.

        Input:
            examples: a list of training examples, where each example is of form
                      (board, pi, v). pi is the MCTS informed policy vector for
                      the given board, and v is its value. The examples has
                      board in its canonical form.
        """
        pass

    def predict(self, board):
        """
        Input:
            board: current board in its canonical form.

        Returns:
            pi: a policy vector for the current board- a numpy array of length
                game.getActionSize
            v: a float in [-1,1] that gives the value of the current board
        """
        pass

    def predict_batch(self, boards):
        """
        Input:
            boards: sequence of canonical boards.

        Returns:
            (pis, vs): policy vectors and scalar values for each board.
        """
        pis, vs = [], []
        for board in boards:
            pi, v = self.predict(board)
            pis.append(pi)
            vs.append(v)
        return pis, vs

    def get_weights_snapshot(self):
        """Return an in-memory deep copy of model weights when supported."""
        nnet = getattr(self, "nnet", None)
        if nnet is not None and hasattr(nnet, "state_dict"):
            return copy.deepcopy(nnet.state_dict())
        model = getattr(nnet, "model", None) if nnet is not None else None
        if model is not None and hasattr(model, "get_weights"):
            return [w.copy() for w in model.get_weights()]
        return None

    def load_weights_snapshot(self, snapshot):
        """Restore weights from an in-memory snapshot returned by get_weights_snapshot."""
        if snapshot is None:
            return False
        nnet = getattr(self, "nnet", None)
        if nnet is not None and hasattr(nnet, "load_state_dict"):
            nnet.load_state_dict(copy.deepcopy(snapshot))
            return True
        model = getattr(nnet, "model", None) if nnet is not None else None
        if model is not None and hasattr(model, "set_weights"):
            model.set_weights([w.copy() for w in snapshot])
            return True
        return False

    def save_checkpoint(self, folder, filename):
        """
        Saves the current neural network (with its parameters) in
        folder/filename
        """
        pass

    def load_checkpoint(self, folder, filename):
        """
        Loads parameters of the neural network from folder/filename
        """
        pass


class PyTorchNNetWrapper(NeuralNet):
    """Shared PyTorch NeuralNet wrapper for games using a standard (pi, v) module."""

    def __init__(self, game, nnet_cls, args, input_shape=None, rng=None):
        self.args = args
        self.nnet = nnet_cls(game, args)
        self.board_size = game.getBoardSize()
        self.input_shape = input_shape if input_shape is not None else self.board_size
        self.action_size = game.getActionSize()
        self.rng = rng if rng is not None else np.random.default_rng()
        if self.args.cuda:
            self.nnet.cuda()

    def train(self, examples):
        import torch
        import torch.optim as optim

        optimizer = optim.Adam(self.nnet.parameters(), lr=self.args.lr)
        for epoch in range(self.args.epochs):
            self.nnet.train()
            pi_losses = AverageMeter()
            v_losses = AverageMeter()
            batch_count = int(len(examples) / self.args.batch_size)
            t = tqdm(range(batch_count), desc=f'Training Net (Epoch {epoch + 1})')
            for _ in t:
                sample_ids = self.rng.integers(len(examples), size=self.args.batch_size)
                boards, pis, vs = list(zip(*[examples[i] for i in sample_ids]))
                boards = torch.FloatTensor(np.asarray([b.astype(np.float64) for b in boards], dtype=np.float32))
                target_pis = torch.FloatTensor(np.asarray(pis, dtype=np.float32))
                target_vs = torch.FloatTensor(np.asarray(vs, dtype=np.float32))
                if self.args.cuda:
                    boards = boards.contiguous().cuda()
                    target_pis = target_pis.contiguous().cuda()
                    target_vs = target_vs.contiguous().cuda()

                out_pi, out_v = self.nnet(boards)
                l_pi = self.loss_pi(target_pis, out_pi)
                l_v = self.loss_v(target_vs, out_v)
                total_loss = l_pi + l_v

                pi_losses.update(l_pi.item(), boards.size(0))
                v_losses.update(l_v.item(), boards.size(0))
                t.set_postfix(Loss_pi=pi_losses, Loss_v=v_losses)

                optimizer.zero_grad()
                total_loss.backward()
                optimizer.step()

    def predict(self, board):
        pis, vs = self.predict_batch([board])
        return pis[0], vs[0]

    def predict_batch(self, boards):
        import torch

        if not boards:
            return [], []
        batch = np.asarray([b.astype(np.float64) for b in boards], dtype=np.float32)
        tensor = torch.from_numpy(batch).view(-1, *self.input_shape)
        if self.args.cuda:
            tensor = tensor.contiguous().cuda()
        self.nnet.eval()
        with torch.no_grad():
            pi, v = self.nnet(tensor)
        return torch.exp(pi).data.cpu().numpy(), v.data.cpu().numpy().reshape(-1)

    def loss_pi(self, targets, outputs):
        import torch
        return -torch.sum(targets * outputs) / targets.size()[0]

    def loss_v(self, targets, outputs):
        import torch
        return torch.sum((targets - outputs.view(-1)) ** 2) / targets.size()[0]

    def save_checkpoint(self, folder='checkpoint', filename='checkpoint.pth.tar'):
        import torch
        os.makedirs(folder, exist_ok=True)
        filepath = os.path.join(folder, filename)
        torch.save({'state_dict': self.nnet.state_dict()}, filepath)

    def load_checkpoint(self, folder='checkpoint', filename='checkpoint.pth.tar'):
        import torch
        filepath = os.path.join(folder, filename)
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"No model in path {filepath}")
        map_location = None if self.args.cuda else 'cpu'
        checkpoint = torch.load(filepath, map_location=map_location)
        self.nnet.load_state_dict(checkpoint['state_dict'])


class KerasNNetWrapper(NeuralNet):
    """Shared TensorFlow/Keras NeuralNet wrapper for games using a standard (pi, v) model."""

    def __init__(self, game, nnet_cls, args):
        self.args = args
        self.nnet = nnet_cls(game, args)
        self.board_size = game.getBoardSize()
        self.action_size = game.getActionSize()

    def _prepare_boards(self, boards):
        return np.asarray([np.asarray(b, dtype=np.float32) for b in boards], dtype=np.float32)

    def train(self, examples):
        input_boards, target_pis, target_vs = list(zip(*examples))
        input_boards = self._prepare_boards(input_boards)
        target_pis = np.asarray(target_pis, dtype=np.float32)
        target_vs = np.asarray(target_vs, dtype=np.float32)
        self.nnet.model.fit(
            x=input_boards,
            y=[target_pis, target_vs],
            batch_size=self.args.batch_size,
            epochs=self.args.epochs,
        )

    def predict(self, board):
        pis, vs = self.predict_batch([board])
        return pis[0], vs[0]

    def predict_batch(self, boards):
        if not boards:
            return [], []
        batch = self._prepare_boards(boards)
        pis, vs = self.nnet.model.predict(batch, verbose=False)
        return pis, np.asarray(vs).reshape(-1)

    def save_checkpoint(self, folder='checkpoint', filename='checkpoint.pth.tar'):
        filename = filename.split(".")[0] + ".weights.h5"
        os.makedirs(folder, exist_ok=True)
        self.nnet.model.save_weights(os.path.join(folder, filename))

    def load_checkpoint(self, folder='checkpoint', filename='checkpoint.pth.tar'):
        base = filename.split(".")[0]
        for ext in (".weights.h5", ".h5"):
            filepath = os.path.join(folder, base + ext)
            if os.path.exists(filepath):
                self.nnet.model.load_weights(filepath)
                return
        raise FileNotFoundError(f"No model in path {os.path.join(folder, base + '.weights.h5')}")
