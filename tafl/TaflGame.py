from __future__ import print_function
import sys
from Game import Game
from .TaflLogic import Board
import numpy as np
from .GameVariants import *
from .Digits import int2base

class TaflGame(Game):

    def __init__(self, name):
        self.name = name
        self.getInitBoard()

    def getInitBoard(self):    
        board=Board(Brandubh())
        if self.name=="Brandubh": board=Board(Brandubh())
        if self.name=="ArdRi": board=Board(ArdRi())
        if self.name=="Tablut": board=Board(Tablut())
        if self.name=="Tawlbwrdd": board=Board(Tawlbwrdd())
        if self.name=="Hnefatafl": board=Board(Hnefatafl())
        if self.name=="AleaEvangelii": board=Board(AleaEvangelii())
        self.n=board.size         
        return board
        

    def getBoardSize(self):
        # (a,b) tuple
        return (self.n, self.n)

    def getActionSize(self):
        # return number of actions
        return self.n**4 

    def getNextState(self, board, player, action):
        # if player takes action on board, return next (board,player)
        # action must be a valid move
        b = board.getCopy()
        move = int2base(action,self.n,4)
        b.execute_move(move, player)
        return (b, -player)

    def getValidMoves(self, board, player):
        # return a fixed size binary vector
        #Note: Ignoreing the passed in player variable since we are not inverting colors for getCanonicalForm and Arena calls with constant 1.
        valids = [0]*self.getActionSize()
        b = board.getCopy()
        legalMoves =  b.get_legal_moves(board.getPlayerToMove())
        if len(legalMoves)==0:
            valids[-1]=1
            return np.array(valids)
        for x1, y1, x2, y2 in legalMoves:
            valids[x1+y1*self.n+x2*self.n**2+y2*self.n**3]=1
        return np.array(valids)

    def getGameEnded(self, board, player):
        # return 0 if not ended, if player 1 won, -1 if player 1 lost
        return board.done*player

    def getCanonicalForm(self, board, player):
        # Asymmetric game: keep board coordinates and turn parity intact;
        # side-to-move is encoded explicitly in board.getPlanes() channel 1.
        return board.getCopy()

    def getSymmetries(self, board, pi):
        # 8-fold dihedral (D4) symmetry on the n x n board and n^4 move policy
        n = self.n
        assert len(pi) == n ** 4
        pi_4d = np.asarray(pi, dtype=np.float64).reshape((n, n, n, n), order='F')

        def transform_xy(x, y, rot, flip):
            for _ in range(rot):
                x, y = y, n - 1 - x
            if flip:
                x = n - 1 - x
            return x, y

        symmetries = []
        for rot in range(4):
            for flip in (False, True):
                new_b = board.getCopy()
                new_b.board = [
                    [*transform_xy(x, y, rot, flip), t]
                    for x, y, t in new_b.board
                ]
                new_b.pieces = [
                    [*transform_xy(x, y, rot, flip), t] if x >= 0 else [x, y, t]
                    for x, y, t in new_b.pieces
                ]

                new_pi_4d = np.zeros_like(pi_4d)
                for x1 in range(n):
                    for y1 in range(n):
                        tx1, ty1 = transform_xy(x1, y1, rot, flip)
                        for x2 in range(n):
                            for y2 in range(n):
                                val = pi_4d[x1, y1, x2, y2]
                                if val != 0:
                                    tx2, ty2 = transform_xy(x2, y2, rot, flip)
                                    new_pi_4d[tx1, ty1, tx2, ty2] = val

                symmetries.append((new_b, new_pi_4d.ravel(order='F').tolist()))
        return symmetries

    def stringRepresentation(self, board):
        #print("->",str(board))
        return str(board)

    def getScore(self, board, player):
        if board.done: return 1000*board.done*player
        return board.countDiff(player)



def display(board):
       render_chars = {
             "-1": "b",
              "0": " ",
              "1": "W",
              "2": "K",
             "10": "#",
             "12": "E",
             "20": "_",
             "22": "x",
       }
       print("---------------------")
       image=board.getImage()

       print("  ", " ".join(str(i) for i in range(len(image))))
       for i in range(len(image)-1,-1,-1):
           print("{:2}".format(i), end=" ")

           row=image[i]
           for col in row:
               c = render_chars[str(col)]
               sys.stdout.write(c)
           print(" ") 
       #if (board.done!=0): print("***** Done: ",board.done)  
       print("---------------------")


