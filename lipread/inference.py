"""Local video inference and explicit push-to-record webcam prototype."""
import time
import sys
import subprocess
import cv2
import numpy as np
import torch
from .train import restore
from .decoder import beam_decode
from .language import CharLanguageModel
from .vision import MouthCropper,preprocess,as_float,FPS


def predict(model,crops,lm=None,lm_weight=.15,length_bonus=0.):
    inp=torch.from_numpy(as_float(np.asarray(crops))).unsqueeze(0).unsqueeze(2)
    with torch.inference_mode():
        logits=model(inp,torch.tensor([inp.shape[1]]))
    return beam_decode(logits.log_softmax(-1)[0].cpu().numpy(),lm=lm,lm_weight=lm_weight,length_bonus=length_bonus)


def load_real(path):
    torch.set_num_threads(4)
    model,ck=restore(path,torch.device("cpu"))
    if ck.get("data_kind")!="real":
        raise ValueError("Synthetic or unmarked checkpoint cannot be used for dictation")
    return model


def infer_file(video,checkpoint,cropped=False,lm_path=None,lm_weight=.15,length_bonus=0.,tracker="haar"):
    model=load_real(checkpoint)
    lm=CharLanguageModel.load(lm_path) if lm_path else None
    text=predict(model,preprocess(video,cropped,tracker),lm,lm_weight,length_bonus)
    print(text)
    return text


def webcam(checkpoint,camera=0,max_seconds=8,lm_path=None,lm_weight=.15,length_bonus=0.,tracker="haar"):
    model=load_real(checkpoint)
    lm=CharLanguageModel.load(lm_path) if lm_path else None
    cropper=MouthCropper(tracker)
    cap=cv2.VideoCapture(camera)
    if not cap.isOpened():
        cropper.close()
        raise RuntimeError("Camera unavailable; check macOS camera permission")
    cap.set(cv2.CAP_PROP_FPS,FPS)
    recording=False
    frames=[]
    times=[]
    transcript=""
    status=f"SPACE: record | C: copy | Q: quit | tracker: {tracker}"

    baseline = cropper.baseline

    def finish():
        if len(frames)<8 or times[-1]-times[0]<.25:
            return "", "Too short / no face"
        if any(b-a>.30 for a,b in zip(times,times[1:])):
            return "", "Face lost; try again"
        targets=np.arange(times[0],times[-1]+.001,1/FPS)
        idx=[int(np.argmin(np.abs(np.asarray(times)-t))) for t in targets]
        result=predict(model,[frames[i] for i in idx],lm,lm_weight,length_bonus)
        return result[:200], "Unverified prediction; C copies text"

    try:
        while True:
            ok,frame=cap.read()
            if not ok:
                raise RuntimeError("Camera stopped")
            now=time.monotonic()
            crop=cropper.crop(frame)
            if baseline and (crop is None or (recording and times and now-times[-1] > .30)):
                if recording:
                    recording = False
                    frames.clear()
                    times.clear()
                    transcript = ""
                    baseline.reset("Clip discarded - recalibrating")
                status = baseline.status
            elif baseline and not recording and not transcript:
                status = baseline.status
            if recording and crop is not None:
                frames.append(crop)
                times.append(now)
            if recording and now-start>=max_seconds:
                recording=False
                transcript,status=finish()
            view=frame.copy()
            cv2.putText(view,"RECORDING - SPACE to stop" if recording else status,(12,28),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,220,0),2)
            for j in range(0,len(transcript),55):
                cv2.putText(view,transcript[j:j+55],(12,55+20*(j//55)),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),2)
            if crop is not None:
                h,w=crop.shape
                view[-h:,-w:]=cv2.cvtColor(crop,cv2.COLOR_GRAY2BGR)
            cv2.imshow("Hush - local prototype",view)
            key=cv2.waitKey(1)&255
            if key in (ord("q"),27):
                break
            if baseline and key == ord("r"):
                baseline.reset()
                recording = False
                frames.clear()
                times.clear()
                transcript = ""
                continue
            if key==32 and (not baseline or crop is not None):
                if recording:
                    recording=False
                    transcript,status=finish()
                else:
                    start=now
                    recording=True
                    frames=[crop] if baseline else []
                    times=[now] if baseline else []
                    transcript=""
            if key==ord("c") and not recording and transcript:
                if sys.platform=="darwin":
                    subprocess.run(["pbcopy"],input=transcript.encode(),check=True)
                    status="Copied - Cmd+V in your app"
                else:
                    print(transcript)
                    status="Printed to terminal"
    finally:
        cropper.close()
        cap.release()
        cv2.destroyAllWindows()
