import logging
import math

import numpy as np
from tqdm import tqdm

log = logging.getLogger(__name__)


def wilson_lower_bound(wins, total, z=1.96):
    """Wilson score interval lower bound for binomial proportion wins/total."""
    if total <= 0:
        return 0.0
    p = wins / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = p + z2 / (2.0 * total)
    margin = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)
    return (center - margin) / denom


def _copy_board(board):
    if hasattr(board, "getCopy"):
        return board.getCopy()
    return np.copy(board)


class Arena():
    """
    An Arena class where any 2 agents can be pit against each other.
    """

    def __init__(self, player1, player2, game, display=None, rng=None):
        """
        Input:
            player 1,2: two functions that takes board as input, return action
            game: Game object
            display: a function that takes board as input and prints it (e.g.
                     display in othello/OthelloGame). Is necessary for verbose
                     mode.
            rng: optional numpy.random.Generator for reproducible openings.
        """
        self.player1 = player1
        self.player2 = player2
        self.game = game
        self.display = display
        self.rng = rng if rng is not None else np.random.default_rng()

    def _sample_opening(self, opening_plies):
        board = self.game.getInitBoard()
        curPlayer = 1
        for _ in range(opening_plies):
            if self.game.getGameEnded(board, curPlayer) != 0:
                break
            valids = self.game.getValidMoves(self.game.getCanonicalForm(board, curPlayer), 1)
            legal = np.flatnonzero(valids)
            if len(legal) == 0:
                break
            action = int(self.rng.choice(legal))
            board, curPlayer = self.game.getNextState(board, curPlayer, action)
        return board, curPlayer

    def playGame(self, verbose=False, initial_state=None):
        """
        Executes one episode of a game.

        Returns:
            either
                winner: player who won the game (1 if player1, -1 if player2)
            or
                draw result returned from the game that is neither 1, -1, nor 0.
        """
        players = [self.player2, None, self.player1]
        if initial_state is not None:
            board = _copy_board(initial_state[0])
            curPlayer = initial_state[1]
        else:
            board = self.game.getInitBoard()
            curPlayer = 1
        it = 0

        for player in players[0], players[2]:
            if hasattr(player, "startGame"):
                player.startGame()

        while self.game.getGameEnded(board, curPlayer) == 0:
            it += 1
            if verbose:
                assert self.display
                print("Turn ", str(it), "Player ", str(curPlayer))
                self.display(board)
            action = players[curPlayer + 1](self.game.getCanonicalForm(board, curPlayer))

            valids = self.game.getValidMoves(self.game.getCanonicalForm(board, curPlayer), 1)

            if valids[action] == 0:
                log.error(f'Action {action} is not valid!')
                log.debug(f'valids = {valids}')
                assert valids[action] > 0

            # Notifying the opponent for the move
            opponent = players[-curPlayer + 1]
            if hasattr(opponent, "notify"):
                opponent.notify(board, action)

            board, curPlayer = self.game.getNextState(board, curPlayer, action)

        for player in players[0], players[2]:
            if hasattr(player, "endGame"):
                player.endGame()

        if verbose:
            assert self.display
            print("Game over: Turn ", str(it), "Result ", str(self.game.getGameEnded(board, 1)))
            self.display(board)
        return curPlayer * self.game.getGameEnded(board, curPlayer)

    def playGames(self, num, verbose=False, opening_plies=0):
        """
        Plays ceil(num / 2) color-alternating pairs of games from shared openings
        (2 * ceil(num / 2) games total, so odd num never drops games).

        Returns:
            oneWon: games won by player1
            twoWon: games won by player2
            draws:  games won by nobody
        """
        if num <= 0:
            return 0, 0, 0

        pairs = math.ceil(num / 2)
        oneWon = 0
        twoWon = 0
        draws = 0
        for _ in tqdm(range(pairs), desc="Arena.playGames"):
            opening = self._sample_opening(opening_plies) if opening_plies > 0 else None

            gameResult = self.playGame(verbose=verbose, initial_state=opening)
            if gameResult == 1:
                oneWon += 1
            elif gameResult == -1:
                twoWon += 1
            else:
                draws += 1

            self.player1, self.player2 = self.player2, self.player1
            try:
                gameResult = self.playGame(verbose=verbose, initial_state=opening)
            finally:
                self.player1, self.player2 = self.player2, self.player1

            if gameResult == -1:
                oneWon += 1
            elif gameResult == 1:
                twoWon += 1
            else:
                draws += 1

        return oneWon, twoWon, draws
