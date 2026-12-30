"""In-memory, eye-relative neutral mouth calibration for the live camera."""
import numpy as np


class FaceBaseline:
    required = 20

    def __init__(self):
        self.reset()

    def reset(self, message="Face camera with lips relaxed"):
        self.samples = []
        self.reference = None
        self.status = message

    def update(self, faces, width, height):
        """Return three source corners in TL, TR, BL order or reject the frame."""
        if not faces or len(faces) != 1:
            self.reset("Keep exactly one face in view")
            return
        points = faces[0].landmark

        def pixel(i):
            return complex(points[i].x * width, points[i].y * height)

        a, b, left, right, upper, lower, nose = map(pixel, (33, 263, 61, 291, 13, 14, 1))
        axis = b - a
        if (not np.isfinite([a, b, left, right, upper, lower, nose]).all()
                or axis.real < 60 or abs(axis.imag) > .45 * axis.real):
            self.reset("Move closer and keep head upright")
            return
        origin = (a + b) / 2
        center = ((upper + lower) / 2 - origin) / axis
        span = abs((right - left) / axis)
        if abs(((nose - origin) / axis).real) > .17 or not .15 < span < .95:
            self.reset("Look straight at camera")
            return

        if self.reference is None:
            if abs(upper - lower) > .12 * abs(right - left):
                self.reset("Gently close lips to calibrate")
                return
            self.samples.append([center.real, center.imag, span])
            if len(self.samples) < self.required:
                self.status = f"Hold still, lips relaxed {len(self.samples)}/{self.required}"
                return
            if np.ptp(self.samples, axis=0).max() > .08:
                self.reset("Hold still and retry")
                return
            self.reference = np.median(self.samples, axis=0)
            self.samples.clear()

        x, y, size = self.reference
        anchor = complex(x, y)
        if abs(center - anchor) > .40 * size:
            self.reset("Mouth moved out of range, recalibrating")
            return
        # Follow head translation, roll and distance without following articulation.
        start = origin + axis * (anchor - size * (1.325 + .55j))
        horizontal = axis * size * 2.65
        vertical = horizontal * .6j
        corners = [start, start + horizontal, start + vertical, start + horizontal + vertical]
        if any(not (0 <= z.real < width and 0 <= z.imag < height) for z in corners):
            self.reset("Center face or step back")
            return
        self.status = "Ready | SPACE record | R reset | Q quit"
        return np.array([[z.real, z.imag] for z in corners[:3]], dtype=np.float32)
