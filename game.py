"""One spymaster turn per board: the LLM gives a hint, the guesser guesses, we score it.

Usage: python game.py [number_of_games] [--model 1.7b|4b] [--thinking] [--adapter runs/<name>/final]
"""
import argparse

from board import Board, Team
from guesser import Guesser
from rewards import reward
from spymaster import MODELS, Spymaster, build_messages


def play_turn(spymaster, guesser, board, team=Team.BLUE):
    reply = spymaster.generate(build_messages(board, team))
    r, info = reward(reply, board, team, guesser)
    return r, info, reply


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("n_games", nargs="?", type=int, default=5)
    parser.add_argument(
        "--model", default="1.7b",
        help=f"one of {', '.join(MODELS)} or any Hugging Face model id",
    )
    parser.add_argument("--thinking", action="store_true", help="turn on Qwen3 reasoning")
    parser.add_argument(
        "--thinking-budget", type=int, default=512,
        help="max reasoning tokens before the model is made to answer",
    )
    parser.add_argument("--adapter", help="trained LoRA weights, e.g. runs/<name>/final")
    args = parser.parse_args()
    n_games = args.n_games

    print("Loading models...")
    spymaster = Spymaster(
        args.model, thinking=args.thinking, thinking_budget=args.thinking_budget,
        adapter=args.adapter,
    )
    print(f"spymaster: {spymaster.model_name}")
    guesser = Guesser()

    total, cut_off = 0, 0
    for seed in range(n_games):
        board = Board(seed)
        r, info, reply = play_turn(spymaster, guesser, board)
        total += r
        cut_off += spymaster.last_cut_off
        print(f"\n--- game {seed} ---")
        print(f"blue:     {', '.join(board.blue)}")
        print(f"assassin: {board.assassin}")
        if "</think>" in reply:
            reasoning, reply = reply.split("</think>", 1)
            note = "cut off, forced to answer" if spymaster.last_cut_off else "finished"
            print(f"thinking: {len(spymaster.tokenizer(reasoning).input_ids)} tokens ({note})")
        print(f"reply:    {reply.strip()!r}")
        if "error" in info:
            print(f"INVALID:  {info['error']}")
        else:
            print(f"targets:  {', '.join(info['targets'])}")
            print(f"hint:     {info['hint']} ({info['number']})  ->  guesses {info['guesses']}")
        print(f"reward:   {r}  (game score {info['game_reward']})")

    print(f"\nmean reward over {n_games} games: {total / n_games:.2f}")
    if args.thinking:
        print(f"thinking cut off in {cut_off}/{n_games} games")


if __name__ == "__main__":
    main()
