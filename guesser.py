from sentence_transformers import SentenceTransformer
from transformers.utils import logging

logging.set_verbosity_error()


class Guesser:
    """Codenames guesser that ranks board words by embedding similarity to the hint."""

    def __init__(self, model_name="all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self._cache = {}  # word -> normalized embedding

    def _embed(self, words):
        missing = [w for w in words if w not in self._cache]
        if missing:
            vecs = self.model.encode(
                [w.lower() for w in missing], normalize_embeddings=True
            )
            self._cache.update(zip(missing, vecs))
        return [self._cache[w] for w in words]

    def guess(self, hint, number, board):
        """Return the `number` board words most similar to `hint`, best first."""
        words = board.blue + board.red + board.bystanders + [board.assassin]

        hint_vec = self._embed([hint])[0]
        word_vecs = self._embed(words)
        scores = [float(hint_vec @ v) for v in word_vecs]

        ranked = sorted(zip(words, scores), key=lambda x: x[1], reverse=True)
        return [w for w, _ in ranked[:number]]
