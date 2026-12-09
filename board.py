import random
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

WORDS = (Path(__file__).parent / "wordlist.txt").read_text(encoding="utf-8").splitlines()

EVAL_SEEDS = range(1000)
TRAIN_SEED_START = 1000

class Team(Enum):
    BLUE = "blue"  # goes first, 9 words
    RED = "red"    # goes second, 8 words

    @property
    def other(self):
        return Team.RED if self == Team.BLUE else Team.BLUE


@dataclass
class View:
    """What a spymaster sees on its turn: the unrevealed words, by type."""
    ours: list
    theirs: list
    bystanders: list
    assassin: str | None  # None once revealed (the game is over by then)
    board_words: list     # the unrevealed words: a hint may not match or overlap any of them


class Board:
    def __init__(self, seed):
        self.seed = seed
        words = list(WORDS)
        random.Random(seed).shuffle(words)
        self.words = words[:25]
        self.blue = words[:9]
        self.red = words[9:17]
        self.bystanders = words[17:24]
        self.assassin = words[24]
        self.revealed = set()

    def team_words(self, team):
        return self.blue if team == Team.BLUE else self.red

    def kind(self, word):
        """'blue', 'red', 'bystander' or 'assassin'."""
        if word in self.blue:
            return "blue"
        if word in self.red:
            return "red"
        if word in self.bystanders:
            return "bystander"
        if word == self.assassin:
            return "assassin"
        raise ValueError(f"{word!r} is not on the board")

    def reveal(self, word):
        self.revealed.add(word)
        return self.kind(word)

    def unrevealed(self, words=None):
        return [w for w in (self.words if words is None else words) if w not in self.revealed]

    def remaining(self, team):
        return len(self.unrevealed(self.team_words(team)))

    def view(self, team):
        return View(
            ours=self.unrevealed(self.team_words(team)),
            theirs=self.unrevealed(self.team_words(team.other)),
            bystanders=self.unrevealed(self.bystanders),
            assassin=None if self.assassin in self.revealed else self.assassin,
            board_words=self.unrevealed(),
        )


def hint_problem(hint, board_words):
    """None if `hint` is a legal hint word, otherwise a short reason. It must be a single word
    of letters that doesn't match, contain or sit inside any unrevealed board word (revealed
    words are covered, as in the real game, and players aren't shown them)."""
    hint = hint.lower()
    if not hint.isalpha():
        return "hint must be a single word of letters"
    for word in board_words:
        w = word.lower().replace(" ", "")
        if hint == w or hint in w or w in hint:
            return f"hint overlaps board word '{word}'"
    return None
