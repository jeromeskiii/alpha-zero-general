import json
import logging
import os
from collections import deque
from pickle import Pickler, Unpickler

import numpy as np
from tqdm import tqdm

from Arena import Arena, wilson_lower_bound
from MCTS import MCTS

log = logging.getLogger(__name__)


class Coach():
    """
    This class executes the self-play + learning. It uses the functions defined
    in Game and NeuralNet. args are specified in main.py.
    """

    def __init__(self, game, nnet, args, rng=None):
        self.game = game
        self.nnet = nnet
        self.pnet = self.nnet.__class__(self.game)  # the competitor network
        self.args = args
        seed = getattr(args, 'seed', None)
        self.rng = rng if rng is not None else np.random.default_rng(seed)
        self.mcts = MCTS(self.game, self.nnet, self.args, rng=self.rng)
        self.trainExamplesHistory = []  # history of examples from args.numItersForTrainExamplesHistory latest iterations
        self.skipFirstSelfPlay = False  # can be overriden in loadTrainExamples()

    def executeEpisode(self):
        """
        This function executes one episode of self-play, starting with player 1.
        As the game is played, each turn is added as a training example to
        trainExamples. The game is played till the game ends. After the game
        ends, the outcome of the game is used to assign values to each example
        in trainExamples.

        It uses a temp=1 if episodeStep < tempThreshold, and thereafter
        uses temp=0.

        Returns:
            trainExamples: a list of examples of the form (canonicalBoard, currPlayer, pi,v)
                           pi is the MCTS informed policy vector, v is +1 if
                           the player eventually won the game, else -1.
        """
        trainExamples = []
        board = self.game.getInitBoard()
        self.curPlayer = 1
        episodeStep = 0

        while True:
            episodeStep += 1
            canonicalBoard = self.game.getCanonicalForm(board, self.curPlayer)
            temp = int(episodeStep < self.args.tempThreshold)

            pi = self.mcts.getActionProb(canonicalBoard, temp=temp, add_root_noise=True)
            sym = self.game.getSymmetries(canonicalBoard, pi)
            for b, p in sym:
                trainExamples.append([b, self.curPlayer, p, None])

            action = int(self.rng.choice(len(pi), p=pi))
            board, self.curPlayer = self.game.getNextState(board, self.curPlayer, action)

            r = self.game.getGameEnded(board, self.curPlayer)

            if r != 0:
                is_draw = abs(r) < 1
                return [
                    (x[0], x[2], 0.0 if is_draw else r * ((-1) ** (x[1] != self.curPlayer)))
                    for x in trainExamples
                ]

    def learn(self):
        """
        Performs numIters iterations with numEps episodes of self-play in each
        iteration. After every iteration, it retrains neural network with
        examples in trainExamples (which has a maximum length of maxlenofQueue).
        It then pits the new neural network against the old one and accepts it
        only if it wins >= updateThreshold fraction of games.
        """

        for i in range(1, self.args.numIters + 1):
            # bookkeeping
            log.info(f'Starting Iter #{i} ...')
            # examples of the iteration
            if not self.skipFirstSelfPlay or i > 1:
                iterationTrainExamples = deque([], maxlen=self.args.maxlenOfQueue)

                for _ in tqdm(range(self.args.numEps), desc="Self Play"):
                    self.mcts = MCTS(self.game, self.nnet, self.args, rng=self.rng)  # reset search tree
                    iterationTrainExamples += self.executeEpisode()

                # save the iteration examples to the history 
                self.trainExamplesHistory.append(iterationTrainExamples)

            if len(self.trainExamplesHistory) > self.args.numItersForTrainExamplesHistory:
                log.warning(
                    f"Removing the oldest entry in trainExamples. len(trainExamplesHistory) = {len(self.trainExamplesHistory)}")
                self.trainExamplesHistory.pop(0)
            # backup history to a file
            # NB! the examples were collected using the model from the previous iteration, so (i-1)  
            self.saveTrainExamples(i - 1)

            # shuffle examples before training
            trainExamples = []
            for e in self.trainExamplesHistory:
                trainExamples.extend(e)
            self.rng.shuffle(trainExamples)

            # training new network, keeping an in-memory copy of the old one when supported
            prev_weights = (
                self.nnet.get_weights_snapshot()
                if hasattr(self.nnet, 'get_weights_snapshot')
                else None
            )
            if prev_weights is not None and hasattr(self.pnet, 'load_weights_snapshot'):
                self.pnet.load_weights_snapshot(prev_weights)
            else:
                self.nnet.save_checkpoint(folder=self.args.checkpoint, filename='temp.pth.tar')
                self.pnet.load_checkpoint(folder=self.args.checkpoint, filename='temp.pth.tar')
            pmcts = MCTS(self.game, self.pnet, self.args, rng=self.rng)

            self.nnet.train(trainExamples)
            nmcts = MCTS(self.game, self.nnet, self.args, rng=self.rng)

            log.info('PITTING AGAINST PREVIOUS VERSION')
            arena = Arena(lambda x: np.argmax(pmcts.getActionProb(x, temp=0)),
                          lambda x: np.argmax(nmcts.getActionProb(x, temp=0)),
                          self.game, rng=self.rng)
            opening_plies = getattr(self.args, 'arenaOpeningPlies', 2)
            pwins, nwins, draws = arena.playGames(self.args.arenaCompare, opening_plies=opening_plies)

            wilson_z = getattr(self.args, 'wilsonZ', 1.96)
            wilson_threshold = getattr(self.args, 'wilsonThreshold', 0.5)
            lb = wilson_lower_bound(nwins, pwins + nwins, z=wilson_z)
            log.info('NEW/PREV WINS : %d / %d ; DRAWS : %d ; WILSON LB : %.4f' % (nwins, pwins, draws, lb))
            if pwins + nwins == 0 or lb < wilson_threshold:
                log.info('REJECTING NEW MODEL')
                if prev_weights is not None and hasattr(self.nnet, 'load_weights_snapshot'):
                    self.nnet.load_weights_snapshot(prev_weights)
                else:
                    self.nnet.load_checkpoint(folder=self.args.checkpoint, filename='temp.pth.tar')
            else:
                log.info('ACCEPTING NEW MODEL')
                self.nnet.save_checkpoint(folder=self.args.checkpoint, filename=self.getCheckpointFile(i))
                self.nnet.save_checkpoint(folder=self.args.checkpoint, filename='best.pth.tar')

    def getCheckpointFile(self, iteration):
        return 'checkpoint_' + str(iteration) + '.pth.tar'

    def saveTrainExamples(self, iteration):
        folder = self.args.checkpoint
        os.makedirs(folder, exist_ok=True)
        if not self.trainExamplesHistory:
            return
        shard_name = f"iter_{iteration:06d}.examples"
        shard_path = os.path.join(folder, shard_name)
        with open(shard_path, "wb") as f:
            Pickler(f).dump(self.trainExamplesHistory[-1])

        index_path = os.path.join(folder, "examples_index.json")
        shards = []
        if os.path.isfile(index_path):
            with open(index_path, "r") as f:
                shards = json.load(f).get("shards", [])
        if shard_name not in shards:
            shards.append(shard_name)
        max_hist = getattr(self.args, 'numItersForTrainExamplesHistory', 20)
        shards = shards[-max_hist:]
        with open(index_path, "w") as f:
            json.dump({"shards": shards, "max_history": max_hist}, f, indent=2)

    def loadTrainExamples(self):
        folder = self.args.load_folder_file[0]
        index_path = os.path.join(folder, "examples_index.json")
        if os.path.isfile(index_path):
            log.info("Sharded trainExamples index found. Loading shards...")
            with open(index_path, "r") as f:
                shards = json.load(f).get("shards", [])
            loaded = []
            for shard_name in shards:
                shard_path = os.path.join(folder, shard_name)
                if os.path.isfile(shard_path):
                    with open(shard_path, "rb") as sf:
                        loaded.append(Unpickler(sf).load())
            if loaded:
                self.trainExamplesHistory = loaded
                self.skipFirstSelfPlay = True
                log.info(f'Loaded {len(loaded)} example shard(s).')
                return

        modelFile = os.path.join(folder, self.args.load_folder_file[1])
        examplesFile = modelFile + ".examples"
        if not os.path.isfile(examplesFile):
            log.warning(f'File "{examplesFile}" with trainExamples not found; continuing without preloaded examples.')
            return
        log.info("File with trainExamples found. Loading it...")
        with open(examplesFile, "rb") as f:
            self.trainExamplesHistory = Unpickler(f).load()
        log.info('Loading done!')

        # examples based on the model were already collected (loaded)
        self.skipFirstSelfPlay = True
