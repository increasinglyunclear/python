"""Measure the randomness in a tree canopy's motion and save it for later use.

Usage:  python3 measure_randomness.py leaves.mp4 [results/]

1. Tracks the canopy (canopy.py) and quantises each point's motion to 1/8 pixel.
2. Estimates min-entropy per sample with the most-common-value estimator from
   NIST SP 800-90B (upper 99% confidence bound on the most likely value).
3. Credits only HALF of that estimate, as a safety margin, and condenses the raw
   samples with SHA-256 into that many output bytes: canopy_A.bin (first half of
   the video) and canopy_B.bin (second half).
4. Computes a "sway spectrum" for each half: how much the canopy moves at each
   frequency (0.05-5 Hz). If it is similar in both halves, it may be a stable
   signature of this particular tree (a hypothesis to test with other trees).

Caveats: the estimator assumes independent samples; neighbouring points and
frames are correlated, so the true figure is lower until full 800-90B testing.
Some of the randomness comes from camera sensor noise, not only the tree.
"""
import hashlib, json, sys
from collections import Counter
from pathlib import Path
import numpy as np
from canopy import CanopyTracker, quantise, frames, fps_of

video = sys.argv[1]
out = Path(sys.argv[2] if len(sys.argv) > 2 else "results"); out.mkdir(exist_ok=True)
fps = fps_of(video)

per_frame, activity, tracker = [], [], None
for i, bgr, gray in frames(video):
    if tracker is None:
        tracker = CanopyTracker(gray); continue
    _, _, local = tracker.step(gray)
    per_frame.append(quantise(local))
    activity.append(np.abs(local).mean() if len(local) else 0.0)
seconds = len(per_frame) / fps

# min-entropy estimate (NIST SP 800-90B, most common value)
raw = np.concatenate([q.reshape(-1) for q in per_frame])
n = len(raw)
p_max = max(Counter(raw.tolist()).values()) / n
p_upper = min(1.0, p_max + 2.576 * np.sqrt(p_max * (1 - p_max) / (n - 1)))
h_min = -np.log2(p_upper)                    # bits per sample
credited_bits = h_min * n / 2                # credit half, as a margin
out_bytes = int(credited_bits // 8)

def condense(chunks, nbytes):
    """SHA-256 conditioning: hash consecutive slices of the raw data into nbytes."""
    blob, result, k = b"".join(chunks), b"", 0
    step = max(1, len(blob) // max(1, nbytes // 32))
    while len(result) < nbytes:
        result += hashlib.sha256(blob[k * step:(k + 1) * step] + k.to_bytes(4, "big")).digest()
        k += 1
    return result[:nbytes]

half = len(per_frame) // 2
raw_bytes = [q.tobytes() for q in per_frame]
(out / "canopy_A.bin").write_bytes(condense(raw_bytes[:half], out_bytes // 2))
(out / "canopy_B.bin").write_bytes(condense(raw_bytes[half:], out_bytes // 2))

def sway_spectrum(a):
    a = np.asarray(a) - np.mean(a)
    power = np.abs(np.fft.rfft(a * np.hanning(len(a)))) ** 2
    freq = np.fft.rfftfreq(len(a), 1 / fps)
    edges = np.linspace(0.05, 5, 25)
    return np.array([power[(freq >= lo) & (freq < hi)].mean() for lo, hi in zip(edges, edges[1:])])

sA, sB = sway_spectrum(activity[:half]), sway_spectrum(activity[half:])
stats = {
    "seconds": round(seconds, 1),
    "raw_samples": n,
    "distinct_values": len(set(raw.tolist())),
    "min_entropy_bits_per_sample": round(float(h_min), 2),
    "credited_bits_per_second": int(credited_bits / seconds),
    "output_bytes_per_half": out_bytes // 2,
    "motion_stamp_A": hashlib.sha256(b"".join(raw_bytes[:half])).hexdigest()[:32],
    "motion_stamp_B": hashlib.sha256(b"".join(raw_bytes[half:])).hexdigest()[:32],
    "sway_spectrum_correlation_between_halves": round(float(np.corrcoef(np.log(sA), np.log(sB))[0, 1]), 2),
}
(out / "canopy_stats.json").write_text(json.dumps(stats, indent=1))
print(json.dumps(stats, indent=1))
