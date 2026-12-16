"""A tiny language model whose word choices are made by the tree.

A word-level trigram model trained on Walt Whitman's *Leaves of Grass* (1855,
public domain). Given the last two words, it lists the words that followed them
in the book, with their counts. Normally a pseudo-random number picks among them,
weighted by count; here that number comes from the canopy's motion instead.

Exactly the same substitution works for a large language model: replace the
random number used when sampling each token (see canopy_llm.py).
"""
import re
from collections import Counter, defaultdict


class WhitmanModel:
    def __init__(self, path="data/whitman-leaves.txt", start=("The", "wind")):
        tokens = re.findall(r"[A-Za-z']+|[.,;!?]", open(path, encoding="utf-8").read())
        self.next = defaultdict(Counter)
        for a, b, c in zip(tokens, tokens[1:], tokens[2:]):
            self.next[(a.lower(), b.lower())][c] += 1
        self.start = start
        self.words = list(start)

    def choose(self, u):
        """Append the next word, chosen by u in [0, 1) (here: from the tree)."""
        options = self.next.get((self.words[-2].lower(), self.words[-1].lower()))
        if not options:  # dead end: restart from the opening words' options
            options = self.next[tuple(w.lower() for w in self.start)]
        total = sum(options.values())
        x, acc = u * total, 0
        for word, count in sorted(options.items()):   # sorted: same u, same word
            acc += count
            if x < acc:
                self.words.append(word)
                return word

    def text(self):
        return re.sub(r" ([.,;!?])", r"\1", " ".join(self.words))


class Randomness:
    """Turn a byte string (canopy randomness) into numbers u in [0, 1), 4 bytes each."""
    def __init__(self, data):
        self.data, self.i = data, 0

    def u(self):
        if self.i + 4 > len(self.data):
            raise RuntimeError("out of canopy randomness")
        v = int.from_bytes(self.data[self.i:self.i + 4], "big")
        self.i += 4
        return v / 2**32
