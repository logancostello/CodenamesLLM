"""Reward for one spymaster move, kept separate from evaluation (evaluate.py).

Board score, from a team's side = the other team's words left - its own words left.
The reward for a move is how much it changes the board score:
  +1 for each of our words revealed, -1 for each of theirs, 0 for a bystander.
  The assassin counts as revealing all of the other team's words, so it costs
  -(their words left): more when we're ahead, less when we're behind.
An invalid hint reveals one of their words (the official penalty), so it scores -1.

The move is played with the game's own turn logic (game.Game.play_turn) on a copy of the
board, so it follows exactly the rules evaluate.py plays by.
"""
from board import Board
from game import Game

REWARD_RULE = ("change in board score (their words left - ours) over our move; "
               "assassin = all their words revealed; invalid hint = one of their words revealed")


def board_score(board, team):
    return board.remaining(team.other) - board.remaining(team)


def copy_board(board):
    b = Board(board.seed)
    b.revealed = set(board.revealed)
    return b


def move_reward(board, team, hint, guesser):
    """Play `hint` for `team` on a copy of `board`. Returns (reward, the turn's record)."""
    b = copy_board(board)
    game = Game(b, {}, guesser)
    game.team = team
    before = board_score(b, team)
    record = game.play_turn(hint, b.view(team))
    if any(kind == "assassin" for _, kind in record["guesses"]):
        after = 0 - b.remaining(team)  # their words all count as revealed
    else:
        after = board_score(b, team)
    return float(after - before), record
