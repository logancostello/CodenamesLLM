"""Full Codenames games between two spymasters sharing one guesser.

Each turn: the team's spymaster gives a hint and a number N; the guesser picks among the
unrevealed words, closest first, up to N, stopping after the first word that isn't the team's.
- A team wins when all its words are revealed (even if the other team revealed the last one).
- Revealing the assassin loses at once: the other team is treated as having found all its words.
- An illegal or unreadable hint ends the turn, and one of the other team's words is revealed
  for them (the official penalty for an invalid clue).
- After `max_turns` turns in total the game is a draw.

Score, from one team's side: a win scores +(the other team's words left), a loss scores
-(its own words left), a draw 0.
"""
import random

from board import Team, View, hint_problem


def _norm(word):
    return " ".join(word.lower().split())


def hint_error(hint, view):
    """None if the hint can be played, otherwise a short reason; also returns the targets in
    the board's spelling."""
    if not hint.word:
        return "could not read a hint", None
    problem = hint_problem(hint.word, view.board_words)
    if problem:
        return problem, None
    if hint.targets is not None:
        ours = {_norm(w): w for w in view.ours}
        if len({_norm(t) for t in hint.targets}) < len(hint.targets):
            return "repeated target", None
        for t in hint.targets:
            if _norm(t) not in ours:
                return f"target '{t}' is not one of our unrevealed words", None
        targets = [ours[_norm(t)] for t in hint.targets]
    else:
        targets = None
    if not hint.number or hint.number < 1:
        return "no number of guesses", None
    return None, targets


class Game:
    def __init__(self, board, players, guesser, max_turns=50):
        """`players`: {Team.BLUE: Player, Team.RED: Player}. Blue goes first."""
        self.board = board
        self.players = players
        self.guesser = guesser
        self.max_turns = max_turns
        self.team = Team.BLUE
        self.turns = []
        self.winner = None   # a Team, or None for a draw / not over
        self.reason = None   # all_words | opponent_revealed_last | assassin | turn_limit
        self.over = False
        self.rng = random.Random(board.seed)  # picks the word revealed for an invalid hint

    @property
    def player(self):
        return self.players[self.team]

    def view(self):
        return self.board.view(self.team)

    def _end(self, winner, reason):
        self.winner, self.reason, self.over = winner, reason, True

    def play_turn(self, hint, view: View):
        """Apply `hint`, given by the current team for `view`, then pass the turn."""
        team, board = self.team, self.board
        error, targets = hint_error(hint, view)
        record = {"team": team.value, "hint": hint.word, "number": hint.number,
                  "targets": targets, "reply": hint.reply, **hint.extra, "guesses": []}
        if error:
            record["error"] = error
            # Official rule: after an invalid clue the other team covers one of its own words
            word = self.rng.choice(board.unrevealed(board.team_words(team.other)))
            board.reveal(word)
            record["penalty_reveal"] = word
            if board.remaining(team.other) == 0:
                self._end(team.other, "opponent_revealed_last")
        else:
            for word in self.guesser.guess(hint.word, hint.number, board.unrevealed()):
                kind = board.reveal(word)
                record["guesses"].append([word, kind])
                if kind == "assassin":
                    self._end(team.other, "assassin")
                elif board.remaining(team) == 0:
                    self._end(team, "all_words")
                elif board.remaining(team.other) == 0:
                    self._end(team.other, "opponent_revealed_last")
                if self.over or kind != team.value:
                    break
        self.turns.append(record)
        if not self.over and len(self.turns) >= self.max_turns:
            self._end(None, "turn_limit")
        self.team = team.other
        return record

    def score(self, team):
        if self.winner is None:
            return 0
        if self.winner == team:
            return self.board.remaining(team.other)
        return -self.board.remaining(team)


def play_games(games, on_turn=None):
    """Play all games to the end in lockstep: on every round, each player gives the hints for
    all the games where it's their turn in one batch. `on_turn(game, record)` is called after
    every turn, e.g. to show it to a human."""
    while True:
        active = [g for g in games if not g.over]
        if not active:
            return games
        by_player = {}
        for g in active:
            by_player.setdefault(id(g.player), []).append(g)
        for group in by_player.values():
            views = [g.view() for g in group]
            for g, view, hint in zip(group, views, group[0].player.give_hints(views)):
                record = g.play_turn(hint, view)
                if on_turn:
                    on_turn(g, record)
