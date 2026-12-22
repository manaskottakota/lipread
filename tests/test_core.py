import numpy as np
import torch
from lipread.text import encode,decode,metrics,TO_ID
from lipread.model import LipReader
from lipread.data import collate
from lipread.vision import as_float

def test_ctc():
    assert decode([TO_ID["h"],TO_ID["h"],TO_ID["i"],0,TO_ID["i"]])=="hii"
    assert encode(" Héllo! ")==encode("hello")

def test_metrics():
    assert metrics(["a b","c"],["a x","c"])["wer"]==1/3
    assert metrics(["hello"],["hello"])["exact"]==1

def test_float():
    assert np.array_equal(as_float(np.array([0,255],dtype=np.uint8)),[-1,1])

def test_forward_backward_and_padding():
    torch.set_num_threads(1)
    torch.manual_seed(4)
    model=LipReader(32,32).eval()
    a=torch.randn(12,1,48,80)
    b=torch.randn(16,1,48,80)
    x,l,y,yl,_=collate([(a,torch.tensor(encode("hi")),"hi"),(b,torch.tensor(encode("hey")),"hey")])
    logits=model(x,l)
    assert logits.shape[:2]==(2,16)
    torch.testing.assert_close(logits[0,:12],model(a[None],torch.tensor([12]))[0],atol=1e-5,rtol=1e-4)
    loss=torch.nn.CTCLoss()(logits.log_softmax(-1).transpose(0,1),y,l,yl)
    loss.backward()
    assert torch.isfinite(loss)
    assert model.output.weight.grad.abs().sum()>0

def test_prefix_beam_repeated_letters():
    from lipread.decoder import beam_decode
    from lipread.text import VOCAB
    logits=np.full((3,len(VOCAB)),-20.)
    logits[0,TO_ID["l"]]=0; logits[1,0]=0; logits[2,TO_ID["l"]]=0
    assert beam_decode(logits)=="ll"

def test_weak_alignment():
    from lipread.alignment import weak_targets
    y=weak_targets("0 1000 sil\n1000 3000 hi\n3000 4000 sp\n4000 5000 a\n5000 6000 sil",12)
    assert len(y)==12 and y[0]==0 and TO_ID["h"] in y and TO_ID[" "] in y

def test_speaker_leakage(tmp_path):
    import json
    import pytest
    from lipread.data import SpeechDataset
    f=tmp_path/"manifest.jsonl"
    f.write_text("\n".join(json.dumps({"path":s+".npy","speaker":"x","split":s}) for s in ["train","val"]))
    with pytest.raises(ValueError,match="Speaker leakage"):
        SpeechDataset(f,"train")

def test_range_zip_entry():
    import io,zipfile
    from lipread.range_grid import RangeReader,extract_entry
    f=io.BytesIO()
    with zipfile.ZipFile(f,"w",compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("s1/example.mpg",b"fake video bytes"*100)
    data=f.getvalue()
    def fetch(url,start,end):return data[start:end+1]
    with zipfile.ZipFile(RangeReader("fake",len(data),fetch)) as z:
        entry=z.getinfo("s1/example.mpg")
    assert extract_entry("fake",len(data),entry,fetch)==b"fake video bytes"*100

def test_word_model():
    from lipread.word_model import WordReader,spans
    assert spans("0 100 sil\n100 900 hi\n900 1000 sil",10)==[(1,9,"hi")]
    model=WordReader(3,32,32)
    out=model(torch.randn(2,8,1,48,80),torch.tensor([6,8]))
    assert out.shape==(2,3)

def test_within_speaker_scope(tmp_path):
    import json
    from lipread.data import SpeechDataset
    f=tmp_path/"manifest.jsonl"
    f.write_text("\n".join(json.dumps({"path":s+".npy","speaker":"one","split":s,"split_group":s,"evaluation_scope":"within-speaker"}) for s in ["train","val"]))
    assert SpeechDataset(f,"train").evaluation_scope=="within-speaker"

def test_ssr_adapter(tmp_path,monkeypatch):
    import hashlib,json
    from lipread import ssr
    root=tmp_path/"ssr";out=tmp_path/"processed"
    for p in ["splits/train","splits/valid","proxies/lip"]:(root/p).mkdir(parents=True,exist_ok=True)
    keys=[f"utt{i}" for i in range(100)]
    train=next(k for k in keys if int(hashlib.sha256(k.encode()).hexdigest()[:8],16)%100>=10)
    val=next(k for k in keys if int(hashlib.sha256(k.encode()).hexdigest()[:8],16)%100<10)
    (root/"splits/train/text").write_text(f"{train} hello\n{val} world\n")
    (root/"splits/valid/text").write_text("heldout silent text\n")
    for key in [train,val,"heldout"]:(root/"proxies/lip"/(key+".mp4")).touch()
    monkeypatch.setattr(ssr,"preprocess",lambda p,already_cropped:np.zeros((30,48,80),dtype=np.uint8))
    ssr.prepare_ssr(root,out)
    rows=[json.loads(x) for x in (out/"manifest.jsonl").read_text().splitlines()]
    assert {r["split"] for r in rows}=={"train","val","test"}
    assert {r["evaluation_scope"] for r in rows}=={"within-speaker"}

def test_resume_training(tmp_path):
    import json
    from argparse import Namespace
    from lipread.train import train
    for split in ("train","val"):
        np.save(tmp_path/(split+".npy"),np.zeros((8,48,80),dtype=np.uint8))
    manifest=tmp_path/"manifest.jsonl"
    manifest.write_text("\n".join(json.dumps({"path":s+".npy","speaker":s,"split":s,"text":"hi"}) for s in ("train","val")))
    args=Namespace(seed=1,threads=1,device="cpu",init_checkpoint=None,resume=None,width=32,hidden=32,manifest=str(manifest),batch=1,workers=0,weak_weight=0.,lr=.001,out=str(tmp_path/"run"),epochs=1,patience=0,data_kind="synthetic")
    train(args)
    args.resume=str(tmp_path/"run/last.pt");args.epochs=2
    train(args)
    history=json.loads((tmp_path/"run/history.json").read_text())
    assert [r["epoch"] for r in history]==[1,2]
