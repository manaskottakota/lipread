"""Shared video-only preprocessing for training and inference."""
from pathlib import Path
import cv2
import numpy as np

FPS = 25
HEIGHT, WIDTH = 48, 80

class MouthCropper:
    def __init__(self):
        self.detector = cv2.CascadeClassifier(cv2.data.haarcascades+"haarcascade_frontalface_default.xml")
        if self.detector.empty():
            raise RuntimeError("OpenCV face detector unavailable")
        self.box = None
        self.missed = 0
        self.frame_index = 0

    def crop(self, frame):
        gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY) if frame.ndim==3 else frame
        self.frame_index += 1
        if self.box is not None and self.frame_index % 4 and self.missed == 0:
            faces = None
        else:
            faces = self.detector.detectMultiScale(gray,1.1,5,minSize=(48,48))
        if faces is None:
            pass
        elif len(faces):
            box = np.array(max(faces,key=lambda b:b[2]*b[3]),dtype=float)
            self.box = box if self.box is None else .65*self.box+.35*box
            self.missed=0
        else:
            self.missed+=1
            if self.box is None or self.missed>8:
                self.box=None
                return None
        x,y,w,h = self.box
        # Lower face crop includes lips, jaw and surrounding facial motion.
        x0,y0 = max(0,int(x+.12*w)),max(0,int(y+.54*h))
        x1,y1 = min(gray.shape[1],int(x+.88*w)),min(gray.shape[0],int(y+1.02*h))
        roi = gray[y0:y1,x0:x1]
        if roi.size==0:
            return None
        return cv2.resize(roi,(WIDTH,HEIGHT),interpolation=cv2.INTER_AREA)

def read_frames(path):
    path = Path(path)
    if path.is_dir():
        frames = []
        for f in sorted(path.iterdir()):
            if f.suffix.lower() in {".jpg",".jpeg",".png"}:
                im = cv2.imread(str(f))
                if im is not None: frames.append(im)
        return frames,FPS
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or FPS
    if not np.isfinite(fps) or fps<=0: fps=FPS
    frames=[]
    try:
        while True:
            ok,frame=cap.read()
            if not ok: break
            frames.append(frame)
    finally:
        cap.release()
    return frames,fps

def preprocess(path, already_cropped=False):
    frames,fps=read_frames(path)
    if not frames:
        raise ValueError(f"No decodable frames: {path}")
    indices=np.minimum(np.round(np.arange(0,len(frames)/fps,1/FPS)*fps).astype(int),len(frames)-1)
    cropper=MouthCropper() if not already_cropped else None
    crops=[]
    missing=0
    for i in indices:
        f=frames[i]
        crop=cv2.resize(cv2.cvtColor(f,cv2.COLOR_BGR2GRAY),(WIDTH,HEIGHT)) if already_cropped else cropper.crop(f)
        if crop is None:
            missing+=1
        crops.append(crop)
    if missing/len(crops)>.15:
        raise ValueError(f"Face tracking failed in {missing}/{len(crops)} frames: {path}")
    good=[i for i,c in enumerate(crops) if c is not None]
    if not good: raise ValueError("No valid mouth crops")
    return np.stack([c if c is not None else crops[min(good,key=lambda j:abs(j-i))] for i,c in enumerate(crops)])

def as_float(crops):
    return crops.astype(np.float32)/127.5-1
