"""Scoring one spymaster reply. Used by game.py, train.py and eval.py."""
from board import Team
from spymaster import check_hint, parse_hint

CORRECT_GUESS_REWARD = 1
OPPONENT_GUESS_REWARD = -1
BYSTANDER_GUESS_REWARD = -0.5
ASSASSIN_GUESS_REWARD = -5
INVALID_HINT_REWARD = -10 

def reward(reply, board, team, guesser):
    """Score one spymaster reply. Returns (reward, info dict)."""
    parsed = parse_hint(reply)
    if parsed is None:
        return INVALID_HINT_REWARD, {"error": "could not parse a hint"}
    hint, number = parsed
    problem = check_hint(hint, number, board, team)
    if problem:
        return INVALID_HINT_REWARD, {"hint": hint, "number": number, "error": problem}

    guesses = guesser.guess(hint, number, board)
    score = score_guesses(board, guesses, team)
    return score, {"hint": hint, "number": number, "guesses": guesses}

def score_guesses(board, guesses, team):
    score = 0
    for guess in guesses:
        if (team == Team.BLUE and guess in board.blue) or (team == Team.RED and guess in board.red):
            score += CORRECT_GUESS_REWARD
            continue # keep guessing after a correct guess

        elif (team == Team.BLUE and guess in board.red) or (team == Team.RED and guess in board.blue):
            score += OPPONENT_GUESS_REWARD
        elif guess in board.bystanders:
            score += BYSTANDER_GUESS_REWARD
        elif guess == board.assassin:
            score = ASSASSIN_GUESS_REWARD
        else:
            raise ValueError(f"Guess {guess} not valid")

        break

    return score
