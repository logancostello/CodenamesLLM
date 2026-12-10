"""Spymasters. Each player turns a batch of board views into a batch of hints, so many games
can be played in lockstep and an LLM can generate all their hints at once."""
import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

from board import hint_problem

HERE = Path(__file__).parent


@dataclass
class Hint:
    word: str | None          # None if nothing usable could be read from the reply
    number: int | None        # how many guesses the guesser makes
    targets: list | None = None  # the words the hint is meant for, if the player names them
    reply: str | None = None  # an LLM's raw text
    extra: dict = field(default_factory=dict)


class Player:
    name = "player"

    def give_hints(self, views):
        """One Hint per View."""
        raise NotImplementedError


class RandomPlayer(Player):
    """A random legal word from a word list, with a random number from 1 to `max_number`
    (never more than its words left)."""

    def __init__(self, words_path=HERE / "common_words.txt", seed=0,
                 max_number=3):
        self.words = [w.strip().lower() for w in Path(words_path).read_text().splitlines()
                      if w.strip()]
        self.rng = random.Random(seed)
        self.max_number = max_number
        self.name = f"random(1-{max_number})"

    def give_hints(self, views):
        hints = []
        for view in views:
            for _ in range(1000):  # redraw until the word is legal on this board
                word = self.rng.choice(self.words)
                if hint_problem(word, view.board_words) is None:
                    break
            number = self.rng.randint(1, min(self.max_number, len(view.ours)))
            hints.append(Hint(word, number))
        return hints


class HumanPlayer(Player):
    """Asks at the terminal for a hint and a number, e.g. "ocean 2". Re-asks until the hint is
    legal, so a typo doesn't cost the turn."""

    name = "human"

    def give_hints(self, views):
        hints = []
        for view in views:
            print(f"\nYour words ({len(view.ours)} left): {', '.join(view.ours)}")
            print(f"Their words ({len(view.theirs)} left): {', '.join(view.theirs)}")
            print(f"Bystanders: {', '.join(view.bystanders)}")
            if view.assassin:
                print(f"Assassin: {view.assassin}")
            while True:
                parts = input("Your hint and number (e.g. ocean 2): ").strip().lower().split()
                if len(parts) != 2 or not parts[1].isdigit():
                    print("  Type one word, a space, then a number.")
                    continue
                word, number = parts[0], int(parts[1])
                problem = hint_problem(word, view.board_words)
                if problem:
                    print(f"  Not allowed: {problem}.")
                elif not 1 <= number <= len(view.ours):
                    print(f"  The number must be between 1 and {len(view.ours)}.")
                else:
                    hints.append(Hint(word, number))
                    break
        return hints


# ---------------------------------------------------------------- LLM spymaster

SYSTEM_PROMPT = """You are the spymaster in the word game Codenames.
You see which team every word on the board belongs to. Your teammate only sees the words.
First choose the words from your team you want your teammate to guess (your targets), then
give a one-word hint that connects them. Your teammate will pick the board words that seem
most related to your hint, one per target, closest first.

Rules:
- The hint must be a NEW word that does not appear anywhere on the board. Never repeat a
  board word, and never use a word that contains or is part of a board word.
- The hint must be a single English word with no spaces, hyphens or digits.
- Every target must be one of your team's words, listed once.

How a turn plays out: your teammate makes up to one guess per target, closest to your hint
first. Guessing continues while the guesses are your team's words and stops at the first
word that isn't. Every word of yours that gets guessed counts, even one you didn't list. A
word of the other team's is revealed for them, a bystander just ends the turn, and the
assassin loses the game. The first team to have all its words revealed wins. A hint that
breaks the rules wastes your turn. Only add a target if the hint clearly points to it.

Goal: connect as many of your team's words as you can, while staying far away from the
other team's words, the bystanders, and above all the assassin (picking it loses the game).

Answer with exactly two lines and nothing else:
1. TARGETS: the words from your team the hint is for, separated by commas. Only list words
   that truly share a connection with the hint; leave out any word that is a stretch.
2. HINT: your hint word.

These only show the format; they are not hints for your board:
TARGETS: Moat
HINT: castle

TARGETS: Cobra, Viper, Python
HINT: snake

TARGETS: Wheat, Autumn
HINT: harvest"""

MODELS = {"1.7b": "Qwen/Qwen3-1.7B", "4b": "Qwen/Qwen3-4B"}


def board_message(view):
    """The user message: only the unrevealed words."""
    lines = [
        f"Your team's words: {', '.join(view.ours)}",
        f"Other team's words: {', '.join(view.theirs)}",
        f"Bystanders: {', '.join(view.bystanders)}",
    ]
    if view.assassin:
        lines.append(f"Assassin: {view.assassin}")
    return "\n".join(lines) + "\n\nGive your hint. It must be a new word, not one of the words above."


def parse_reply(text):
    """(hint text, stated number or None, list of targets or None) from a reply. The hint text
    is whatever follows HINT: on its line, minus formatting and a trailing number; whether it
    is one legal word is checked by the game."""
    text = text.split("</think>")[-1]
    hint_line = re.search(r"HINT:([^\n]*)", text, re.IGNORECASE)
    targets_line = re.search(r"TARGETS:([^\n]*)", text, re.IGNORECASE)
    hint, number = None, None
    if hint_line:
        m = re.match(r"(.*?)[\s,]*(\d+)?\s*$", hint_line.group(1).replace("*", "").strip())
        hint = m.group(1).strip().lower() or None
        number = int(m.group(2)) if m.group(2) else None
    targets = None
    if targets_line:
        targets = [t.strip(" *.\t") for t in targets_line.group(1).split(",")]
        targets = [t for t in targets if t]
    return hint, number, targets


def chat_prompt(tokenizer, system_prompt, view):
    """The exact text an LLM spymaster is given for `view` (non-thinking mode)."""
    messages = [{"role": "system", "content": system_prompt},
                {"role": "user", "content": board_message(view)}]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def hint_from_reply(reply, stated_number=False):
    """Turn an LLM reply into a Hint. The number is the count of TARGETS, or with
    `stated_number` (runs 1-3's format) the number written after the hint."""
    word, stated, targets = parse_reply(reply)
    if stated_number:
        return Hint(word, stated, None, reply, {"targets_written": targets})
    return Hint(word, len(targets) if targets else None, targets, reply)


class LLMPlayer(Player):
    """A Qwen model, optionally with trained LoRA weights, generating greedily by default.

    With an adapter from runs/<name>/..., the system prompt is the one that run trained with
    (from runs/<name>/config.json). If that prompt asks for a number after the hint (runs 1-3),
    the stated number is used; otherwise the number is the count of TARGETS."""

    def __init__(self, model="4b", adapter=None, temperature=0.0, batch_size=64,
                 max_new_tokens=64):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        model_id = MODELS.get(model.lower(), model)
        self.name = model if adapter is None else f"{model}+{adapter}"
        self.system_prompt = SYSTEM_PROMPT
        if adapter is not None:
            config = Path(adapter).parent / "config.json"
            if config.exists():
                self.system_prompt = json.loads(config.read_text())["system_prompt"]
        # Runs 1-3's format examples end in a number ("HINT: castle 1")
        self.stated_number = bool(re.search(r"HINT: castle \d", self.system_prompt))

        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
        net = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
        if adapter is not None:
            from peft import PeftModel
            net = PeftModel.from_pretrained(net, adapter).merge_and_unload()
        self.model = net.to(self.device).eval()
        self.temperature = temperature
        self.batch_size = batch_size
        self.max_new_tokens = max_new_tokens

    def prompt(self, view):
        return chat_prompt(self.tokenizer, self.system_prompt, view)

    def generate(self, prompts):
        replies = []
        for i in range(0, len(prompts), self.batch_size):
            enc = self.tokenizer(prompts[i:i + self.batch_size], return_tensors="pt",
                                 padding=True).to(self.device)
            sampling = (dict(do_sample=True, temperature=self.temperature, top_p=1.0, top_k=0)
                        if self.temperature > 0 else dict(do_sample=False))
            with self.torch.no_grad():
                out = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, **sampling)
            replies += self.tokenizer.batch_decode(out[:, enc["input_ids"].shape[1]:],
                                                   skip_special_tokens=True)
        return replies

    def give_hints(self, views):
        return [hint_from_reply(r, self.stated_number)
                for r in self.generate([self.prompt(v) for v in views])]


def load_player(spec, seed=0, words=None, random_max=3, temperature=0.0):
    """A player from a spec: random | human | 1.7b | 4b | <model>:<adapter path>."""
    if spec == "random":
        return RandomPlayer(words or HERE / "common_words.txt", seed=seed,
                            max_number=random_max)
    if spec == "human":
        return HumanPlayer()
    model, _, adapter = spec.partition(":")
    return LLMPlayer(model, adapter or None, temperature=temperature)
