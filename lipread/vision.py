"Shared video-only preprocessing; optional landmark crop for controlled comparisons."
from pathlib import Path
import cv2
import numpy as np
from .calibration import FaceBaseline

FPS = 25
HEIGHT, WIDTH = 48, 80


class MouthCropper:
    """Track a face and return a stable lower-face ROI.

    haar preserves the crop distribution used by existing GRID checkpoints.
    landmark is an experimental MediaPipe Face Mesh crop for webcam studies;
    it must not silently replace the training-time crop on existing checkpoints.
    """
    def __init__(self, mode="haar"):
        if mode not in {"haar", "landmark", "calibrated"}:
            raise ValueError("tracker must be 'haar' or 'landmark' or 'calibrated'")
        self.mode = mode
        self.baseline = FaceBaseline() if mode == "calibrated" else None
        self.box = None
        self.missed = 0
        self.frame_index = 0
        if mode == "haar":
            self.detector = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )
            if self.detector.empty():
                raise RuntimeError("OpenCV face detector unavailable")
            self.mesh = None
        else:
            try:
                import mediapipe as mp
            except ImportError as exc:
                raise RuntimeError(
                    "Landmark tracking requires the optional dependency: "
                    "pip install -e '.[tracking]'"
                ) from exc
            self.mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=2 if self.baseline else 1,
                refine_landmarks=False,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self.detector = None

    def _haar_box(self, gray):
        self.frame_index += 1
        if self.box is not None and self.frame_index % 4 and self.missed == 0:
            return self.box
        faces = self.detector.detectMultiScale(gray, 1.1, 5, minSize=(48, 48))
        if len(faces):
            candidate = np.asarray(max(faces, key=lambda b: b[2] * b[3]), dtype=float)
            self.box = candidate if self.box is None else 0.65 * self.box + 0.35 * candidate
            self.missed = 0
            return self.box
        self.missed += 1
        if self.box is None or self.missed > 8:
            self.box = None
            return None
        return self.box

    def _landmark_box(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if frame.ndim == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
        result = self.mesh.process(rgb)
        if not result.multi_face_landmarks:
            self.missed += 1
            if self.missed > 2:
                self.box = None
            return None
        self.missed = 0
        height, width = rgb.shape[:2]
        points = result.multi_face_landmarks[0].landmark
        # Mouth corners and upper/lower inner-lip landmarks define a scale-aware ROI.
        left, right, upper, lower = (points[i] for i in (61, 291, 13, 14))
        lx, rx = left.x * width, right.x * width
        mouth_width = max(8.0, abs(rx - lx))
        mouth_center_x = (lx + rx) / 2
        mouth_center_y = ((upper.y + lower.y) / 2) * height
        # Include lips, chin and adjacent lower-face motion, not just the lip slit.
        roi_width = 2.65 * mouth_width
        roi_height = 1.65 * mouth_width
        x0 = np.clip(mouth_center_x - roi_width / 2, 0, width - 1)
        x1 = np.clip(mouth_center_x + roi_width / 2, 1, width)
        y0 = np.clip(mouth_center_y - 0.35 * mouth_width, 0, height - 1)
        y1 = np.clip(mouth_center_y + 1.30 * mouth_width, 1, height)
        candidate = np.array([x0, y0, x1 - x0, y1 - y0], dtype=float)
        self.box = candidate if self.box is None else 0.55 * self.box + 0.45 * candidate
        return self.box

    def crop(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        if self.baseline:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB if frame.ndim == 3 else cv2.COLOR_GRAY2RGB)
            faces = self.mesh.process(rgb).multi_face_landmarks
            source = self.baseline.update(faces, gray.shape[1], gray.shape[0])
            if source is None:
                return None
            target = np.float32([[0, 0], [WIDTH-1, 0], [0, HEIGHT-1]])
            transform = cv2.getAffineTransform(source, target)
            return cv2.warpAffine(gray, transform, (WIDTH, HEIGHT))
        box = self._haar_box(gray) if self.mode == "haar" else self._landmark_box(frame)
        if box is None:
            return None
        x, y, w, h = box
        if self.mode == "haar":
            # Preserve the original lower-face crop used to train published checkpoints.
            x0, y0 = max(0, int(x + .12 * w)), max(0, int(y + .54 * h))
            x1, y1 = min(gray.shape[1], int(x + .88 * w)), min(gray.shape[0], int(y + 1.02 * h))
        else:
            x0, y0 = max(0, int(x)), max(0, int(y))
            x1, y1 = min(gray.shape[1], int(x + w)), min(gray.shape[0], int(y + h))
        roi = gray[y0:y1, x0:x1]
        if roi.size == 0:
            return None
        return cv2.resize(roi, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)

    def close(self):
        if self.mesh is not None:
            self.mesh.close()
            self.mesh = None


def read_frames(path):
    path = Path(path)
    if path.is_dir():
        frames = []
        for f in sorted(path.iterdir()):
            if f.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                im = cv2.imread(str(f))
                if im is not None:
                    frames.append(im)
        return frames, FPS
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or FPS
    if not np.isfinite(fps) or fps <= 0:
        fps = FPS
    frames = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        cap.release()
    return frames, fps


def preprocess(path, already_cropped=False, tracker="haar"):
    frames, fps = read_frames(path)
    if not frames:
        raise ValueError(f"No decodable frames: {path}")
    indices = np.minimum(
        np.round(np.arange(0, len(frames) / fps, 1 / FPS) * fps).astype(int),
        len(frames) - 1,
    )
    cropper = MouthCropper(tracker) if not already_cropped else None
    crops = []
    missing = 0
    try:
        for i in indices:
            frame = frames[i]
            crop = (
                cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (WIDTH, HEIGHT))
                if already_cropped else cropper.crop(frame)
            )
            if crop is None:
                missing += 1
            crops.append(crop)
    finally:
        if cropper is not None:
            cropper.close()
    if missing / len(crops) > .15:
        raise ValueError(f"Face tracking failed in {missing}/{len(crops)} frames: {path}")
    good = [i for i, crop in enumerate(crops) if crop is not None]
    if not good:
        raise ValueError("No valid mouth crops")
    return np.stack([
        crop if crop is not None else crops[min(good, key=lambda j: abs(j - i))]
        for i, crop in enumerate(crops)
    ])


def as_float(crops):
    return crops.astype(np.float32) / 127.5 - 1
