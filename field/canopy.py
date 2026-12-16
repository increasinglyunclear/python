"""Shared code: track points on a tree canopy in a video and measure their motion.

The canopy is treated as a *physical reservoir*: each tracked point (a leaf or
twig) is one unit, and its frame-to-frame motion is that unit's state. The wind
drives the reservoir; we only observe it.

Method: Shi-Tomasi corners + pyramidal Lucas-Kanade optical flow (OpenCV), with a
forward-backward check to drop unreliable tracks. Camera shake is removed by
subtracting the median motion of all points each frame, leaving the canopy's own
("local") motion. Lost points are replaced so the reservoir stays ~N units.
"""
import cv2
import numpy as np

QUANT = 8  # motion is quantised to 1/8 pixel: above the tracker's noise floor


class CanopyTracker:
    def __init__(self, first_gray, n_points=120, min_distance=25):
        self.n = n_points
        self.min_distance = min_distance
        self.prev = first_gray
        self.frame = 1                      # index of the next frame to be processed
        self.drift = np.zeros(2)            # accumulated camera motion (pixels)
        self.pts = self._detect(first_gray, [])
        self.ids = list(range(len(self.pts)))
        self.next_id = len(self.pts)

    def _detect(self, gray, existing):
        """Find new trackable corners, keeping clear of points already tracked."""
        mask = np.full(gray.shape, 255, np.uint8)
        for x, y in existing:
            cv2.circle(mask, (int(x), int(y)), self.min_distance, 0, -1)
        p = cv2.goodFeaturesToTrack(gray, self.n, 0.01, self.min_distance, mask=mask)
        return np.zeros((0, 1, 2), np.float32) if p is None else p.astype(np.float32)

    def step(self, gray):
        """Advance one frame.

        Returns (ids, positions, local_motion): for every point that survived this
        frame, its id, its new (x, y) position and its drift-removed motion (dx, dy).
        """
        lk = dict(winSize=(21, 21), maxLevel=3)
        ids, pos, local = [], np.zeros((0, 2)), np.zeros((0, 2))
        if len(self.pts):
            p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, gray, self.pts, None, **lk)
            back, st2, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev, p1, None, **lk)
            good = ((st.reshape(-1) == 1) & (st2.reshape(-1) == 1)
                    & (np.abs(back - self.pts).reshape(-1, 2).max(1) < 1.0))
            d = (p1 - self.pts).reshape(-1, 2)
            camera = np.median(d[good], 0) if good.any() else np.zeros(2)
            self.drift += camera
            local = (d - camera)[good]
            self.pts = p1[good]
            self.ids = [i for i, k in zip(self.ids, good) if k]
            ids, pos = list(self.ids), self.pts.reshape(-1, 2).copy()
        # top up the reservoir every 5 frames if it has lost more than 20% of its units
        if len(self.pts) < self.n * 0.8 and self.frame % 5 == 0:
            new = self._detect(gray, self.pts.reshape(-1, 2))[: self.n - len(self.pts)]
            self.pts = np.concatenate([self.pts, new])
            self.ids += list(range(self.next_id, self.next_id + len(new)))
            self.next_id += len(new)
        self.prev = gray
        self.frame += 1
        return ids, pos, local


def quantise(local_motion):
    """Raw randomness samples: motion rounded to 1/QUANT pixel, as 16-bit integers."""
    return np.round(local_motion * QUANT).astype(np.int16)


def frames(video_path):
    """Yield (frame_index, bgr_frame, gray_frame) for every frame of a video."""
    cap = cv2.VideoCapture(video_path)
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        yield i, f, cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        i += 1


def fps_of(video_path):
    return cv2.VideoCapture(video_path).get(cv2.CAP_PROP_FPS)
