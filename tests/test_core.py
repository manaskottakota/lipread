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
