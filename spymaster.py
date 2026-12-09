import re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from board import Team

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

Scoring: your teammate makes one guess per target, and every guess is scored. Each guess
that is one of your targets earns points, and hitting more targets in one turn is worth much
more. Each guess that is not a target costs points, even another of your team's words, and
the assassin anywhere among the guesses is a big loss. Only list a target if the hint
clearly points to it.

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


def board_words(board):
    return board.blue + board.red + board.bystanders + [board.assassin]


def _board_message(ours, theirs, bystanders, assassin):
    return (
        f"Your team's words: {', '.join(ours)}\n"
        f"Other team's words: {', '.join(theirs)}\n"
        f"Bystanders: {', '.join(bystanders)}\n"
        f"Assassin: {assassin}\n\n"
        "Give your hint. It must be a new word, not one of the words above."
    )


def build_messages(board, team):
    """Chat messages asking the spymaster for a hint for `team`."""
    ours, theirs = (board.blue, board.red) if team == Team.BLUE else (board.red, board.blue)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": _board_message(ours, theirs, board.bystanders, board.assassin)},
    ]


def _norm(word):
    return " ".join(word.lower().split())


def parse_hint(text):
    """Pull (hint, targets) out of the model's reply, or None if it isn't in the format.
    `targets` is the list of words written after TARGETS:, as the model wrote them."""
    # Ignore any reasoning so a "HINT:" inside it doesn't count
    text = text.split("</think>")[-1]
    hint = re.search(r"HINT:\s*\**\s*([A-Za-z]+)", text, re.IGNORECASE)
    line = re.search(r"TARGETS:([^\n]*)", text, re.IGNORECASE)
    if not hint or not line:
        return None
    targets = [t.strip(" *.\t") for t in line.group(1).split(",")]
    return hint.group(1).lower(), [t for t in targets if t]


def check_hint(hint, targets, board, team):
    """Return (targets as spelled on the board, None) if the hint is legal,
    otherwise (None, a short reason it isn't)."""
    ours = {_norm(w): w for w in (board.blue if team == Team.BLUE else board.red)}
    if not targets:
        return None, "no targets"
    if len({_norm(t) for t in targets}) < len(targets):
        return None, "repeated target"
    for t in targets:
        if _norm(t) not in ours:
            return None, f"target '{t}' is not one of our words"
    for word in board_words(board):
        w = word.lower().replace(" ", "")
        if hint == w or hint in w or w in hint:
            return None, f"hint overlaps board word '{word}'"
    return [ours[_norm(t)] for t in targets], None


# Short names for the models we use; any other Hugging Face model id also works
MODELS = {
    "1.7b": "Qwen/Qwen3-1.7B",
    "4b": "Qwen/Qwen3-4B",
}


class Spymaster:
    """A local Hugging Face chat model that gives Codenames hints."""

    # Added when thinking runs out of budget, so the model closes its reasoning and answers
    FORCE_CONCLUSION = "\n\nI'm out of time, so I'll commit to my best hint now.\n</think>\n\n"

    def __init__(
        self,
        model_name="1.7b",
        thinking=False,
        dtype="bfloat16",
        thinking_budget=512,
        answer_tokens=64,
        adapter=None,
    ):
        """`adapter`: optional path to trained LoRA weights, e.g. runs/<name>/final or
        runs/<name>/checkpoint-100. They're applied on top of `model_name`."""
        model_name = MODELS.get(model_name.lower(), model_name)
        self.model_name = model_name if adapter is None else f"{model_name} + {adapter}"
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=getattr(torch, dtype))
        if adapter is not None:
            from peft import PeftModel

            # Fold the LoRA weights into the model so generation runs at full speed
            model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
        self.model = model.to(self.device)
        self.thinking = thinking
        self.thinking_budget = thinking_budget
        self.answer_tokens = answer_tokens
        self.end_think_id = self.tokenizer.convert_tokens_to_ids("</think>")
        self.last_cut_off = False  # True if the last reply hit the thinking budget

    def _sample(self, input_ids, max_new_tokens):
        """Continue `input_ids` (1 x n) and return only the new tokens."""
        # Qwen3's recommended sampling settings for each mode
        temperature, top_p = (0.6, 0.95) if self.thinking else (0.7, 0.8)
        out = self.model.generate(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            top_k=20,
        )
        return out[:, input_ids.shape[1]:]

    def generate(self, messages):
        """Return the model's raw reply text.

        With thinking on, the reasoning gets at most `thinking_budget` tokens. If it hasn't
        finished by then, FORCE_CONCLUSION is appended to close the reasoning and the model
        writes its answer with up to `answer_tokens` more tokens.
        """
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self.thinking,
        )
        prompt_ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.device)
        self.last_cut_off = False

        if not self.thinking:
            new = self._sample(prompt_ids, self.answer_tokens)
            return self.tokenizer.decode(new[0], skip_special_tokens=True)

        new = self._sample(prompt_ids, self.thinking_budget + self.answer_tokens)
        think_done = (new[0] == self.end_think_id).nonzero()
        if len(think_done):
            # Finished thinking in time; the answer was written in the same pass
            if think_done[0].item() < self.thinking_budget:
                return self.tokenizer.decode(new[0], skip_special_tokens=True)
            # Only closed its thinking by running into the answer allowance: still cut off

        # Over budget: keep the first `thinking_budget` tokens of reasoning, force an ending
        self.last_cut_off = True
        reasoning = new[:, :self.thinking_budget]
        forced = self.tokenizer(
            self.FORCE_CONCLUSION, return_tensors="pt", add_special_tokens=False
        ).input_ids.to(self.device)
        so_far = torch.cat([prompt_ids, reasoning, forced], dim=1)
        answer = self._sample(so_far, self.answer_tokens)
        reply = torch.cat([reasoning, forced, answer], dim=1)
        return self.tokenizer.decode(reply[0], skip_special_tokens=True)
