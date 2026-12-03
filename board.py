import random
from enum import Enum
from pathlib import Path

WORDS = (Path(__file__).parent / "wordlist.txt").read_text(encoding="utf-8").splitlines()

# Board seeds. game.py's demo uses 0-99, evaluation uses 100-199, and training draws
# from 1000 upward, so the model is never trained on a board it's evaluated on.
EVAL_SEEDS = range(100, 200)
TRAIN_SEED_START = 1000

class Team(Enum):
    BLUE = 1
    RED = 2

class Board:

    def __init__(self, seed):
        self.seed = seed
        words = list(WORDS)
        random.Random(seed).shuffle(words)
        self.blue = words[:9]
        self.red = words[9:17]
        self.bystanders = words[17:24]
        self.assassin = words[24]