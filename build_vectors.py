"""Build the compact word-vector files the GloVe and Numberbatch guessers load.

Reads the downloaded originals from downloads/vectors/ and writes vectors/glove.npz and
vectors/numberbatch.npz: normalized float16 vectors for
    - GloVe's 100,000 most frequent all-letter words (GloVe lists words by frequency),
    - every board word (wordlist.txt; phrases like "ice cream" as "ice_cream" where the
      source has them) and every word in common_words.txt.
That covers any hint a player is likely to give; a guesser that lacks a hint word sits out
for that hint (see guesser.py).

Sources (downloaded once by hand):
    GloVe 6B, 300d (Stanford NLP, Pennington et al. 2014), public domain (PDDL):
        https://huggingface.co/stanfordnlp/glove/resolve/main/glove.6B.zip
    ConceptNet Numberbatch 19.08, English (Speer et al. 2017), CC BY-SA 4.0:
        https://conceptnet.s3.amazonaws.com/downloads/2019/numberbatch/numberbatch-en-19.08.txt.gz

Usage: python build_vectors.py
"""
import gzip
import io
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
SRC = HERE / "downloads" / "vectors"
OUT = HERE / "vectors"
TOP_GLOVE = 100_000


def wanted_words():
    board = [w.strip().lower().replace(" ", "_") for w in (HERE / "wordlist.txt").read_text().splitlines() if w.strip()]
    common = [w.strip().lower() for w in (HERE / "common_words.txt").read_text().splitlines() if w.strip()]
    return set(board) | set(common)


def save(name, words, vecs):
    vecs = np.array(vecs, dtype=np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / f"{name}.npz", words=np.array(words), vecs=vecs.astype(np.float16))
    print(f"{name}: {len(words)} words -> {OUT / (name + '.npz')}")


def build_glove(must):
    words, vecs, rank = [], [], 0
    with zipfile.ZipFile(SRC / "glove.6B.zip") as z:
        for line in io.TextIOWrapper(z.open("glove.6B.300d.txt"), encoding="utf-8"):
            word, rest = line.split(" ", 1)
            rank += 1
            if word.isalpha() and (rank <= TOP_GLOVE or word in must):
                words.append(word)
                vecs.append(np.array(rest.split(), dtype=np.float32))
    save("glove", words, vecs)
    return set(words)


def build_numberbatch(keep):
    words, vecs = [], []
    with gzip.open(SRC / "numberbatch-en-19.08.txt.gz", "rt", encoding="utf-8") as f:
        next(f)  # header: count and dimension
        for line in f:
            word, rest = line.split(" ", 1)
            if word in keep:
                words.append(word)
                vecs.append(np.array(rest.split(), dtype=np.float32))
    save("numberbatch", words, vecs)


def main():
    must = wanted_words()
    glove_words = build_glove(must)
    # Numberbatch keeps the same vocabulary, plus the board's phrases (e.g. ice_cream)
    build_numberbatch(glove_words | must)
    missing = {"glove": sorted(w for w in must if w not in glove_words and "_" not in w)}
    print("word-list or board words GloVe lacks:", missing["glove"][:20], len(missing["glove"]))


if __name__ == "__main__":
    main()
