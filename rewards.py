"""Scoring one spymaster reply. Used by game.py, train.py and eval.py.

The reply names its targets and a hint; the guesser picks the top N board words for the hint,
N being the number of targets. Two scores come out of each reply:
  reward       what training optimizes. All N guesses are scored, with no stopping:
               +1 per target guessed, minus misses (-1 other team, -0.5 bystander, -0.5 one of
               our words that wasn't a target). If every guess is a target, the score is
               curve(N) instead. The assassin anywhere in the N gives -5 flat
  game_reward  the plain game score, for reference only: guesses in order, +1 for each of our
               words (targeted or not) until the first wrong guess, which gives -1 / -0.5, or
               -5 for the assassin; no curve
"""
from board import Team
from spymaster import check_hint, parse_hint

ASSASSIN_GUESS_REWARD = -5
INVALID_HINT_REWARD = -10
REWARD_RULE = ("all N guesses scored: target hits - misses (other team 1, bystander 0.5, "
               "untargeted own word 0.5); all N hit = curve(N); assassin in top N = -5; "
               "curve(x) = x + (x-1)^1.5 above 1")
OPPONENT_MISS = 1
BYSTANDER_MISS = 0.5
UNTARGETED_MISS = 0.5


def reward(reply, board, team, guesser):
    """Score one spymaster reply. Returns (reward, info dict); info["game_reward"] is the
    plain game score."""
    parsed = parse_hint(reply)
    if parsed is None:
        return INVALID_HINT_REWARD, {"error": "could not parse a hint and targets",
                                     "game_reward": INVALID_HINT_REWARD}
    hint, written = parsed
    targets, problem = check_hint(hint, written, board, team)
    if problem:
        return INVALID_HINT_REWARD, {"hint": hint, "targets": written, "error": problem,
                                     "game_reward": INVALID_HINT_REWARD}

    guesses = guesser.guess(hint, len(targets), board)
    return score_targets(board, guesses, team, targets), {
        "hint": hint,
        "targets": targets,
        "number": len(targets),
        "guesses": guesses,
        "game_reward": score_guesses(board, guesses, team),
    }


def curve(x):
    """Much more reward for connecting more words: x + (x-1)^1.5 above 1."""
    return x if x <= 1 else x + (x - 1) ** 1.5


def score_targets(board, guesses, team, targets):
    """Training reward: every guess is scored, in any order, with no stopping. Only a perfect
    set gets the curve, so a long target list can't profit from partial hits."""
    if board.assassin in guesses:
        return ASSASSIN_GUESS_REWARD
    ours, theirs = (board.blue, board.red) if team == Team.BLUE else (board.red, board.blue)
    hits, misses = 0, 0
    for guess in guesses:
        if guess in targets:
            hits += 1
        elif guess in ours:
            misses += UNTARGETED_MISS
        elif guess in theirs:
            misses += OPPONENT_MISS
        elif guess in board.bystanders:
            misses += BYSTANDER_MISS
        else:
            raise ValueError(f"Guess {guess} not valid")
    if hits == len(guesses):
        return curve(hits)
    return hits - misses


def score_guesses(board, guesses, team):
    """Plain game score: guesses in order, stopping at the first wrong one."""
    ours, theirs = (board.blue, board.red) if team == Team.BLUE else (board.red, board.blue)
    score = 0
    for guess in guesses:
        if guess in ours:
            score += 1
            continue  # keep guessing after a correct guess
        if guess in theirs:
            score -= 1
        elif guess in board.bystanders:
            score -= 0.5
        elif guess == board.assassin:
            return ASSASSIN_GUESS_REWARD
        else:
            raise ValueError(f"Guess {guess} not valid")
        break
    return score
