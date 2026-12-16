"""Play one game of Codenames as a spymaster against a chosen opponent, at the terminal.

You give a hint and a number each turn; the same guesser both teams use picks the words.

Usage:
    python play.py                                  # against the random player
    python play.py 4b:runs/sixth_try/final          # against a trained model
    python play.py 4b --team red --seed 1234        # choose your side and the board
"""
import argparse
import random

from board import Board, Team
from game import Game, play_games
from guesser import Guesser
from players import HumanPlayer, load_player

REASONS = {
    "all_words": "found all their words",
    "opponent_revealed_last": "had their last word revealed by the other team",
    "assassin": "won because the other team hit the assassin",
    "turn_limit": "nobody: the turn limit was reached",
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("opponent", nargs="?", default="random",
                   help="random | oracle | oracle:<max words> | 1.7b | 4b | <model>:<adapter path>")
    p.add_argument("--team", choices=["blue", "red", "random"], default="random",
                   help="blue goes first with 9 words, red second with 8")
    p.add_argument("--seed", type=int, help="board seed (default: a random board)")
    p.add_argument("--words", help="word list for the random player")
    p.add_argument("--guesser", default="combined",
                   help="combined | minilm | qwen | glove | numberbatch | a sentence-transformers id")
    args = p.parse_args()

    seed = args.seed if args.seed is not None else random.randrange(10_000, 1_000_000)
    you = Team(args.team) if args.team != "random" else random.choice(list(Team))
    print("Loading...")
    guesser = Guesser(args.guesser)
    opponent = load_player(args.opponent, seed=seed, words=args.words, guesser=guesser)
    game = Game(Board(seed), {you: HumanPlayer(), you.other: opponent}, guesser)

    print(f"\nBoard {seed}. You are {you.value.upper()} "
          f"({'first, 9 words' if you == Team.BLUE else 'second, 8 words'}) "
          f"against {opponent.name}.")

    def show(game, turn):
        mine = turn["team"] == you.value
        who = "You" if mine else "Opponent"
        if "error" in turn:
            print(f"\n{who}: hint {turn['hint']!r} was invalid ({turn['error']}). Turn over, and "
                  f"{turn['penalty_reveal']} ({'theirs' if mine else 'yours'}) is revealed as a penalty.")
            return
        if not mine:
            print(f"\nOpponent's hint: {turn['hint']} {turn['number']}")
        label = {you.value: "yours", you.other.value: "theirs",
                 "bystander": "bystander", "assassin": "ASSASSIN"}
        guesses = turn["guesses"]
        print(f"{'Your' if mine else 'Their'} guesses: "
              + (", ".join(f"{w} ({label[k]})" for w, k in guesses) or "none"))
        if len(guesses) < turn["number"] and (not guesses or guesses[-1][1] == turn["team"]) \
                and not game.over:
            print("  (the guesser stopped: no other word clearly fits the hint)")

    play_games([game], on_turn=show)

    board = game.board
    print("\n" + "=" * 50)
    if game.winner is None:
        print(f"Draw: {REASONS['turn_limit']}.")
    else:
        winner = "You" if game.winner == you else "Your opponent"
        print(f"{winner} {REASONS[game.reason]}.")
    print(f"Your score: {game.score(you):+d}  (your words left: {board.remaining(you)}, "
          f"theirs: {board.remaining(you.other)})")
    print(f"\nBlue: {', '.join(board.blue)}\nRed: {', '.join(board.red)}\n"
          f"Bystanders: {', '.join(board.bystanders)}\nAssassin: {board.assassin}")


if __name__ == "__main__":
    main()
