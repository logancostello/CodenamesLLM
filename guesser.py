"""Codenames guessers: rank the board's words by how related they are to a hint.

Four kinds of model, and a combination of them:
    minilm, qwen   sentence embeddings (sentence-transformers)
    glove          word vectors learned from which words appear together (GloVe 6B)
    numberbatch    word vectors built from a common-sense knowledge graph (ConceptNet)
    combined       all four: each one's similarities to the board words are turned into
                   z-scores for that hint (so models with different scales count equally),
                   averaged, and ranked by the average. It only guesses words it is confident
                   about: a word must score at least MIN_Z, and guessing stops at the first
                   word that doesn't (MIN_Z = 1.5: the word clearly stands out for the hint)

Every guesser has scores(hints, words) -> a hints x words matrix; rank() and guess() are
built on it, and the oracle player uses it to try thousands of hints at once.
GloVe and Numberbatch need vectors/*.npz (python build_vectors.py). A hint one of them
doesn't know scores NaN there, so it sits out and the others decide.
"""
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
VECTORS = HERE / "vectors"

SENTENCE_MODELS = {
    "minilm": "all-MiniLM-L6-v2",
    "qwen": "Qwen/Qwen3-Embedding-0.6B",
}
WORD_VECTORS = ("glove", "numberbatch")
COMBINED = ("minilm", "qwen", "glove", "numberbatch")
MIN_Z = 1.5  # the combined guesser's confidence cutoff


class BaseGuesser:
    model_name = "?"
    min_z = None  # the lowest score it will still guess on; None = always make all N guesses

    def scores(self, hints, words):
        """A len(hints) x len(words) matrix: higher = more related."""
        raise NotImplementedError

    def rank(self, hint, words):
        """`words` ordered from most to least related to `hint`."""
        s = np.nan_to_num(self.scores([hint], words)[0], nan=-np.inf)
        return [words[i] for i in np.argsort(-s, kind="stable")]

    def guess(self, hint, number, words):
        """The `number` words most related to `hint`, best first, stopping at the first word
        the guesser isn't confident about (score below min_z). May be empty."""
        s = np.nan_to_num(self.scores([hint], words)[0], nan=-np.inf)
        guesses = []
        for i in np.argsort(-s, kind="stable")[:number]:
            if self.min_z is not None and s[i] < self.min_z:
                break
            guesses.append(words[i])
        return guesses


class VectorGuesser(BaseGuesser):
    """Cosine similarity between unit vectors; NaN for a word with no vector."""

    def vectors(self, words):
        raise NotImplementedError

    def scores(self, hints, words):
        return self.vectors(hints) @ self.vectors(words).T


class SentenceGuesser(VectorGuesser):
    def __init__(self, name):
        from sentence_transformers import SentenceTransformer
        from transformers.utils import logging
        logging.set_verbosity_error()
        self.model_name = SENTENCE_MODELS.get(name, name)
        self.model = SentenceTransformer(self.model_name)
        # Embeddings are kept on disk too, so the oracle's word list is embedded only once
        self.cache_path = VECTORS / f"cache_{self.model_name.replace('/', '_')}.npz"
        self._cache = {}
        if self.cache_path.exists():
            c = np.load(self.cache_path)
            self._cache = dict(zip(c["words"].tolist(), c["vecs"].astype(np.float32)))

    def vectors(self, words):
        keys = [w.lower() for w in words]
        missing = list(dict.fromkeys(k for k in keys if k not in self._cache))
        if missing:
            vecs = self.model.encode(missing, normalize_embeddings=True, batch_size=256)
            self._cache.update(zip(missing, np.asarray(vecs, dtype=np.float32)))
            if len(missing) >= 100:  # a big batch, like a word list: worth saving
                VECTORS.mkdir(exist_ok=True)
                np.savez(self.cache_path, words=np.array(list(self._cache)),
                         vecs=np.array(list(self._cache.values()), dtype=np.float16))
        return np.array([self._cache[k] for k in keys])


class WordVectorGuesser(VectorGuesser):
    def __init__(self, name):
        path = VECTORS / f"{name}.npz"
        if not path.exists():
            raise SystemExit(f"{path} is missing: run python build_vectors.py")
        data = np.load(path)
        self.model_name = name
        self.index = {w: i for i, w in enumerate(data["words"].tolist())}
        self.vecs = data["vecs"].astype(np.float32)
        self.dim = self.vecs.shape[1]

    def vector(self, word):
        """A unit vector for a word or phrase (ice_cream if the source has it, otherwise the
        mean of its words), or NaN if unknown."""
        w = word.lower().strip()
        if w.replace(" ", "_") in self.index:
            return self.vecs[self.index[w.replace(" ", "_")]]
        parts = [self.vecs[self.index[p]] for p in w.split() if p in self.index]
        if not parts or len(parts) < len(w.split()):
            return np.full(self.dim, np.nan, dtype=np.float32)
        v = np.mean(parts, axis=0)
        return v / np.linalg.norm(v)

    def vectors(self, words):
        return np.array([self.vector(w) for w in words])


class CombinedGuesser(BaseGuesser):
    """Averages each guesser's z-scored similarities, so every guesser counts equally.

    A z-score says how much a word stands out for this hint compared with typical words: each
    guesser's similarity to the board word, minus that hint's mean similarity to a fixed
    reference set (all the words in wordlist.txt), divided by their std. A fixed reference
    keeps the scale the same however many words are left on the board."""

    def __init__(self, names=COMBINED, min_z=MIN_Z):
        self.parts = [make_guesser(n) for n in names]
        self.min_z = min_z
        self.model_name = (f"combined(" + ", ".join(p.model_name for p in self.parts)
                           + f"; guesses only z >= {min_z:g})")
        self.reference = (HERE / "wordlist.txt").read_text(encoding="utf-8").split("\n")
        self.reference = [w for w in self.reference if w.strip()]
        self._ref_stats = [{} for _ in self.parts]  # per guesser: hint -> (mean, std)

    def reference_stats(self, k, hints):
        """Mean and std of guesser k's similarity of each hint to the reference words."""
        cache = self._ref_stats[k]
        missing = list(dict.fromkeys(h for h in hints if h not in cache))
        if missing:
            s = self.parts[k].scores(missing, self.reference)
            cache.update(zip(missing, zip(s.mean(axis=1), s.std(axis=1))))
        stats = np.array([cache[h] for h in hints])
        return stats[:, :1], stats[:, 1:]

    def scores(self, hints, words):
        zs = []
        for k, p in enumerate(self.parts):
            mean, std = self.reference_stats(k, hints)
            zs.append((p.scores(hints, words) - mean) / np.where(std > 0, std, 1))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # a hint no guesser knows: NaN
            return np.nanmean(zs, axis=0)


def make_guesser(name="combined"):
    """combined | minilm | qwen | glove | numberbatch | a sentence-transformers model id."""
    if name == "combined":
        return CombinedGuesser()
    if name in WORD_VECTORS:
        return WordVectorGuesser(name)
    return SentenceGuesser(name)


Guesser = make_guesser  # the name the rest of the code uses
GUESSERS = ("combined", *COMBINED)
