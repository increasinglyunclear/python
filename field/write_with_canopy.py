"""Write with the tree: the Whitman model completes "The wind", with every word
chosen by canopy randomness (from measure_randomness.py).

Usage:  python3 write_with_canopy.py [results/] [n_words]

Different stretches of wind give different texts; the same stretch always gives
the same text (the choice is deterministic given the tree's motion).
"""
import sys
from pathlib import Path
from tree_words import WhitmanModel, Randomness

res = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
n = int(sys.argv[2]) if len(sys.argv) > 2 else 70
lines = []
for half in "AB":
    model, r = WhitmanModel(), Randomness((res / f"canopy_{half}.bin").read_bytes())
    for _ in range(n):
        model.choose(r.u())
    lines.append(f"Wind {half}: {model.text()}")
(res / "whitman_passages.txt").write_text("\n\n".join(lines) + "\n")
print("\n\n".join(lines))
