from sentence_transformers import SentenceTransformer
from transformers.utils import logging

logging.set_verbosity_error()


class Guesser:
    """Codenames guesser that ranks words by embedding similarity to the hint."""

    def __init__(self, model_name="all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self._cache = {}  # word -> normalized embedding

    def _embed(self, words):
        missing = [w for w in words if w not in self._cache]
        if missing:
            vecs = self.model.encode([w.lower() for w in missing], normalize_embeddings=True)
            self._cache.update(zip(missing, vecs))
        return [self._cache[w] for w in words]

    def rank(self, hint, words):
        """`words` ordered from most to least similar to `hint`."""
        hint_vec = self._embed([hint])[0]
        scores = [float(hint_vec @ v) for v in self._embed(words)]
        return [w for _, w in sorted(zip(scores, words), key=lambda x: x[0], reverse=True)]

    def guess(self, hint, number, words):
        """The `number` words most similar to `hint`, best first."""
        return self.rank(hint, words)[:number]
