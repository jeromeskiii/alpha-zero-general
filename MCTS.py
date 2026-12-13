from collections import OrderedDict
import hashlib
import logging
import math

import numpy as np

EPS = 1e-8

log = logging.getLogger(__name__)


class MCTS():
    """
    Iterative, batched MCTS with optional root Dirichlet noise and bounded caches.
    """

    def __init__(self, game, nnet, args, rng=None):
        self.game = game
        self.nnet = nnet
        self.args = args
        self.rng = rng if rng is not None else np.random.default_rng()
        self.max_cache_size = getattr(args, 'mctsMaxCacheSize', 50000)
        self.batch_size = max(1, int(getattr(args, 'mctsBatchSize', 8)))

        self.Qsa = {}  # stores Q values for s,a
        self.Nsa = {}  # stores #times edge s,a was visited
        self.Ns = {}   # stores #times board s was visited
        self.Ps = OrderedDict()  # bounded cache of initial policies
        self.Es = OrderedDict()  # bounded cache of terminal outcomes
        self.Vs = OrderedDict()  # bounded cache of valid moves

    def _state_key(self, canonicalBoard):
        raw = self.game.stringRepresentation(canonicalBoard)
        if isinstance(raw, str):
            raw = raw.encode('utf-8')
        return hashlib.blake2b(raw, digest_size=16).digest()

    def _cache_put(self, cache, key, value):
        cache[key] = value
        if len(cache) > self.max_cache_size:
            cache.popitem(last=False)

    def _predict_batch(self, boards):
        if hasattr(self.nnet, 'predict_batch'):
            return self.nnet.predict_batch(boards)
        pis, vs = [], []
        for board in boards:
            pi, v = self.nnet.predict(board)
            pis.append(pi)
            vs.append(v)
        return pis, vs

    def _expand_leaf(self, s, board, pi, valids=None):
        if valids is None:
            valids = self.game.getValidMoves(board, 1)
        p = np.asarray(pi, dtype=np.float64) * valids
        sum_p = float(np.sum(p))
        if sum_p > 0:
            p /= sum_p
        else:
            log.error("All valid moves were masked, doing a workaround.")
            p = np.asarray(valids, dtype=np.float64)
            p /= float(np.sum(p))
        self._cache_put(self.Ps, s, p)
        self._cache_put(self.Vs, s, valids)
        self.Ns.setdefault(s, 0)

    def _apply_dirichlet_noise(self, s):
        eps = float(getattr(self.args, 'dirichletEpsilon', 0.25))
        alpha = float(getattr(self.args, 'dirichletAlpha', 0.3))
        if eps <= 0 or s not in self.Ps or s not in self.Vs:
            return
        valids = self.Vs[s]
        legal = np.flatnonzero(valids)
        if len(legal) <= 1:
            return
        noise = self.rng.dirichlet(np.full(len(legal), alpha, dtype=np.float64))
        p = np.array(self.Ps[s], dtype=np.float64, copy=True)
        p[legal] = (1.0 - eps) * p[legal] + eps * noise
        self.Ps[s] = p

    def _select_action(self, s, virtual_losses):
        valids = self.Vs[s]
        ps = self.Ps[s]
        ns = self.Ns.get(s, 0)
        sqrt_ns = math.sqrt(ns)
        sqrt_ns_eps = math.sqrt(ns + EPS)
        cpuct = self.args.cpuct

        cur_best = -float('inf')
        best_act = -1
        for a in range(self.game.getActionSize()):
            if valids[a]:
                vl = virtual_losses.get((s, a), 0)
                if (s, a) in self.Qsa:
                    nsa = self.Nsa[(s, a)]
                    q = (self.Qsa[(s, a)] * nsa - vl) / (nsa + vl)
                    u = q + cpuct * ps[a] * sqrt_ns / (1 + nsa + vl)
                else:
                    q = -1.0 if vl > 0 else 0.0
                    u = q + cpuct * ps[a] * sqrt_ns_eps / (1 + vl)

                if u > cur_best:
                    cur_best = u
                    best_act = a
        return best_act

    def _backpropagate(self, path, v):
        for s, a in reversed(path):
            if (s, a) in self.Qsa:
                nsa = self.Nsa[(s, a)]
                self.Qsa[(s, a)] = (nsa * self.Qsa[(s, a)] + v) / (nsa + 1)
                self.Nsa[(s, a)] = nsa + 1
            else:
                self.Qsa[(s, a)] = v
                self.Nsa[(s, a)] = 1
            self.Ns[s] = self.Ns.get(s, 0) + 1
            v = -v

    def _traverse(self, canonicalBoard, virtual_losses):
        """Iteratively walk to a terminal node or unexpanded leaf."""
        board = canonicalBoard
        path = []
        while True:
            s = self._state_key(board)
            if s not in self.Es:
                self._cache_put(self.Es, s, self.game.getGameEnded(board, 1))
            if self.Es[s] != 0:
                return path, s, board, True

            if s not in self.Ps:
                return path, s, board, False

            a = self._select_action(s, virtual_losses)
            path.append((s, a))
            next_s, next_player = self.game.getNextState(board, 1, a)
            board = self.game.getCanonicalForm(next_s, next_player)

    def search(self, canonicalBoard):
        """Perform a single iterative MCTS simulation."""
        path, s, leaf_board, is_terminal = self._traverse(canonicalBoard, {})
        if is_terminal:
            v = -float(self.Es[s])
        else:
            pi, val = self.nnet.predict(leaf_board)
            self._expand_leaf(s, leaf_board, pi)
            v = -float(np.asarray(val).reshape(-1)[0])
        self._backpropagate(path, v)
        return v

    def _search_batch(self, canonicalBoard, count):
        virtual_losses = {}
        pending = []
        unique_leaves = {}

        for _ in range(count):
            path, s, leaf_board, is_terminal = self._traverse(canonicalBoard, virtual_losses)
            if is_terminal:
                self._backpropagate(path, -float(self.Es[s]))
                continue
            for edge in path:
                virtual_losses[edge] = virtual_losses.get(edge, 0) + 1
            pending.append((path, s))
            if s not in unique_leaves:
                unique_leaves[s] = leaf_board

        if not pending:
            return

        keys = list(unique_leaves.keys())
        boards = [unique_leaves[k] for k in keys]
        pis, vs = self._predict_batch(boards)

        leaf_values = {}
        for s, board, pi, val in zip(keys, boards, pis, vs):
            self._expand_leaf(s, board, pi)
            leaf_values[s] = -float(np.asarray(val).reshape(-1)[0])

        for path, s in pending:
            self._backpropagate(path, leaf_values[s])

    def getActionProb(self, canonicalBoard, temp=1, add_root_noise=False):
        """
        Perform numMCTSSims simulations starting from canonicalBoard.

        Returns:
            probs: a policy vector where the probability of the ith action is
                   proportional to Nsa[(s,a)]**(1./temp)
        """
        sims_left = int(self.args.numMCTSSims)
        root_key = self._state_key(canonicalBoard)

        if add_root_noise and sims_left > 0:
            if root_key not in self.Ps:
                self.search(canonicalBoard)
                sims_left -= 1
            self._apply_dirichlet_noise(root_key)

        while sims_left > 0:
            step = min(self.batch_size, sims_left)
            self._search_batch(canonicalBoard, step)
            sims_left -= step

        counts = [self.Nsa[(root_key, a)] if (root_key, a) in self.Nsa else 0 for a in range(self.game.getActionSize())]

        if temp == 0:
            bestAs = np.array(np.argwhere(counts == np.max(counts))).flatten()
            bestA = int(self.rng.choice(bestAs))
            probs = [0] * len(counts)
            probs[bestA] = 1
            return probs

        counts = [x ** (1. / temp) for x in counts]
        counts_sum = float(sum(counts))
        if counts_sum == 0:
            if root_key in self.Ps:
                return self.Ps[root_key].tolist()
            valids = self.game.getValidMoves(canonicalBoard, 1)
            return (valids / float(np.sum(valids))).tolist()
        probs = [x / counts_sum for x in counts]
        return probs
