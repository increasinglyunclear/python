"""Make the demo video: the canopy as a reservoir, and the tree choosing words live.

Usage:  python3 make_demo_video.py leaves.mp4 out.mp4 [results/]

Draws on each frame:
- every tracked point (reservoir unit) with a short trail; six units circled;
- left panel: measurements from the video (units, state size, camera drift
  removed, canopy activity, six units' sideways motion, randomness rate);
- right panel: "the tree chooses the words". Every STEP frames (0.5 s at 30 fps)
  the drift-removed motion of the frames just shown is hashed (SHA-256) and the
  first 4 bytes pick the next word of the Whitman model. So the text is chosen
  by the motion on screen at that moment, in real time, not added afterwards.
Also writes results/live_passage.txt: the text, then each word with its time
and canopy value.

Writes an intermediate mp4v file; re-encode for sharing, e.g.
  ffmpeg -i out.mp4 -c:v libx264 -crf 23 -pix_fmt yuv420p -movflags +faststart demo.mp4
"""
import hashlib, json, sys, textwrap
from collections import deque
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from canopy import CanopyTracker, quantise, frames, fps_of
from tree_words import WhitmanModel

video, out_path = sys.argv[1], sys.argv[2]
res = Path(sys.argv[3] if len(sys.argv) > 3 else "results"); res.mkdir(exist_ok=True)
STEP = 15                       # frames per word (0.5 s at 30 fps)
HIGHLIGHT = [(255, 120, 120), (120, 200, 255), (255, 200, 90),
             (170, 255, 140), (220, 140, 255), (255, 255, 255)]

# the randomness rate shown on screen comes from measure_randomness.py
try:
    rate = json.loads((res / "canopy_stats.json").read_text())["credited_bits_per_second"]
    rate_text = f"~{round(rate, -3):,} bits/s"
except Exception:
    rate_text = "run measure_randomness.py"

def font(names, size):
    """First available font from a list (Linux DejaVu, then common macOS fonts)."""
    for n in names:
        try:
            return ImageFont.truetype(n, size)
        except OSError:
            pass
    return ImageFont.load_default(size)

DV = "/usr/share/fonts/truetype/dejavu/"
MAC = "/System/Library/Fonts/Supplemental/"
f_title = font([DV + "DejaVuSans-Bold.ttf", MAC + "Arial Bold.ttf"], 20)
f_label = font([DV + "DejaVuSans.ttf", MAC + "Arial.ttf"], 12)
f_small = font([DV + "DejaVuSans.ttf", MAC + "Arial.ttf"], 11)
f_value = font([DV + "DejaVuSansMono.ttf", "/System/Library/Fonts/Menlo.ttc"], 15)
f_poem = font([DV + "DejaVuSerif.ttf", MAC + "Georgia.ttf"], 17)

fps = fps_of(video)
model = WhitmanModel()
word_log, motion_buffer = [], []
tracker, writer = None, None
trails, sideways = {}, {}                    # per unit: recent positions / sideways motion
circled, activity, activity_hist = [], deque(maxlen=15), deque(maxlen=150)

for t, frame, gray in frames(video):
    H, W = frame.shape[:2]
    if tracker is None:
        tracker = CanopyTracker(gray)
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
        ids, pos, local = list(tracker.ids), tracker.pts.reshape(-1, 2), np.zeros((0, 2))
    else:
        ids, pos, local = tracker.step(gray)
        # --- the tree chooses the next word every STEP frames ---
        motion_buffer.append(quantise(local).tobytes())
        if len(motion_buffer) >= STEP:
            digest = hashlib.sha256(b"".join(motion_buffer)).digest()
            motion_buffer.clear()
            u = int.from_bytes(digest[:4], "big") / 2**32
            word_log.append((round(t / fps, 2), round(u, 3), model.choose(u)))

    # update per-unit histories (for trails and traces)
    for k, i in enumerate(ids):
        trails.setdefault(i, deque(maxlen=12)).append(tuple(pos[k]))
        if len(local):
            sideways.setdefault(i, deque(maxlen=90)).append(local[k, 0])
    for i in list(trails):
        if i not in set(ids) and i not in tracker.ids:
            trails.pop(i, None); sideways.pop(i, None)
    activity.append(float(np.linalg.norm(local, axis=1).mean()) if len(local) else 0.0)
    a = float(np.mean(activity)); activity_hist.append(a)

    # keep six circled units; replace any that are lost
    alive = set(ids); circled = [i for i in circled if i in alive]
    candidates = sorted([i for i in ids if i not in circled and len(sideways.get(i, ())) > 20],
                        key=lambda i: -trails[i][-1][0])
    while len(circled) < 6 and candidates:
        circled.append(candidates.pop(len(candidates) // 2 if len(candidates) > 1 else 0))

    # --- draw points and trails on the darkened frame ---
    vis = (frame * 0.72).astype(np.uint8)
    for i in ids:
        tr = trails[i]
        if len(tr) > 1:
            cv2.polylines(vis, [np.array(tr, np.int32).reshape(-1, 1, 2)], False, (160, 230, 230), 1, cv2.LINE_AA)
        cv2.circle(vis, tuple(int(v) for v in tr[-1]), 3, (80, 255, 255), -1, cv2.LINE_AA)
    for k, i in enumerate(circled):
        r, g, b = HIGHLIGHT[k]
        cv2.circle(vis, tuple(int(v) for v in trails[i][-1]), 8, (b, g, r), 2, cv2.LINE_AA)

    # --- panels ---
    im = Image.fromarray(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)).convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0)); D = ImageDraw.Draw(ov)
    D.rounded_rectangle((16, 16, 500, 82), 8, fill=(0, 0, 0, 150))
    D.text((30, 22), "Field Computing", font=f_title, fill="white")
    D.text((30, 46), "Offline machine learning with natural processes. Here, a tree in the wind:", font=f_label, fill=(210, 210, 210))
    D.text((30, 62), "each point is one unit of a physical reservoir computer", font=f_label, fill=(210, 210, 210))

    x0, y0, x1, y1 = 16, H - 336, 396, H - 16
    D.rounded_rectangle((x0, y0, x1, y1), 8, fill=(0, 0, 0, 165))
    y = y0 + 12
    def row(label, value):
        global y
        D.text((x0 + 14, y), label, font=f_label, fill=(170, 170, 170))
        D.text((x0 + 170, y - 2), value, font=f_value, fill="white"); y += 24
    D.text((x0 + 14, y), "MEASURED FROM VIDEO", font=f_small, fill=(120, 220, 220)); y += 20
    row("Reservoir units", f"{len(ids):4d} points")
    row("State per frame", f"{2 * len(ids):4d} values")
    d = tracker.drift
    row("Camera drift", f"removed ({d[0]:+.0f},{d[1]:+.0f} px)")
    row("Canopy activity", f"{a:5.2f} px/frame")
    bar = int(min(a / 0.8, 1) * (x1 - x0 - 28))
    D.rectangle((x0 + 14, y, x1 - 14, y + 6), fill=(60, 60, 60))
    D.rectangle((x0 + 14, y, x0 + 14 + bar, y + 6), fill=(120, 220, 220)); y += 14
    h = np.array(activity_hist)
    if len(h) > 1:
        xs = np.linspace(x0 + 14, x1 - 14, 150)[-len(h):]
        D.line(list(zip(xs, y + 28 - np.clip(h / 0.8, 0, 1) * 28)), fill=(120, 220, 220), width=1)
    D.text((x1 - 74, y + 30), "last 5 s", font=f_small, fill=(140, 140, 140)); y += 46
    D.text((x0 + 14, y), "6 UNITS' MOTION (sideways, last 3 s)", font=f_small, fill=(170, 170, 170)); y += 16
    for k, i in enumerate(circled):
        v = np.array(sideways.get(i, ()))
        if len(v) > 1:
            xs = np.linspace(x0 + 14, x1 - 14, 90)[-len(v):]
            D.line(list(zip(xs, y + k * 11 + 6 - np.clip(v, -0.7, 0.7) * 7)), fill=HIGHLIGHT[k] + (255,), width=1)
    y += 72
    D.line((x0 + 14, y, x1 - 14, y), fill=(90, 90, 90)); y += 8
    row("Randomness", rate_text)
    D.text((x0 + 14, y - 4), "conservative estimate, NIST SP 800-90B method", font=f_small, fill=(150, 150, 150))

    px0, py0, px1, py1 = W - 520, H - 300, W - 16, H - 46
    D.rounded_rectangle((px0, py0, px1, py1), 8, fill=(0, 0, 0, 170))
    D.text((px0 + 14, py0 + 12), "THE TREE CHOOSES THE WORDS", font=f_small, fill=(255, 190, 90))
    D.text((px0 + 14, py0 + 28), "Every half-second, this canopy's motion picks the next word", font=f_small, fill=(170, 170, 170))
    D.text((px0 + 14, py0 + 42), "from a small model trained on Whitman's Leaves of Grass (1855)", font=f_small, fill=(170, 170, 170))
    lines = textwrap.wrap(model.text(), width=46)[-7:]
    for k, line in enumerate(lines):
        D.text((px0 + 14, py0 + 66 + 24 * k), line, font=f_poem,
               fill=(255, 255, 255) if k == len(lines) - 1 else (220, 220, 220))
    if word_log:
        _, u, w = word_log[-1]
        D.text((px0 + 14, py1 - 22), f'last pick: canopy value {u:.3f}  ->  "{w}"', font=f_small, fill=(120, 220, 220))
    D.text((W - 150, H - 34), f"t = {t / fps:5.1f} s", font=f_value, fill=(230, 230, 230))

    im = Image.alpha_composite(im, ov).convert("RGB")
    writer.write(cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR))

writer.release()
(res / "live_passage.txt").write_text(
    model.text() + "\n\ntime_s\tcanopy_value\tword\n" + "\n".join(f"{a}\t{b}\t{c}" for a, b, c in word_log) + "\n")
print(f"{t + 1} frames, {len(model.words)} words -> {out_path}")
