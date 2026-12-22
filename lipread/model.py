"""Motion-aware visual sequence recognizer, initialized from scratch."""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from .text import VOCAB

class ResidualTemporal(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.conv = nn.Conv1d(width,width,5,padding=2*dilation,dilation=dilation,groups=width)
        self.mix = nn.Conv1d(width,width,1)
        self.norm = nn.LayerNorm(width)
        self.dropout = nn.Dropout(.1)

    def forward(self, x, valid):
        y = self.conv((x*valid).transpose(1,2))
        y = self.mix(torch.nn.functional.gelu(y)).transpose(1,2)
        return self.norm(x + self.dropout(y))*valid

class LipReader(nn.Module):
    """Input [B,T,1,48,80], output [B,T,vocabulary]. No microphone input."""
    def __init__(self, width=128, hidden=128):
        super().__init__()
        self.config = {"width": width, "hidden": hidden}
        # Spatial stream receives both appearance and signed inter-frame motion.
        layers = []
        for a,b in [(2,24),(24,48),(48,80)]:
            layers += [nn.Conv2d(a,b,3,stride=2,padding=1,bias=False),
                       nn.GroupNorm(8,b), nn.SiLU()]
        self.spatial = nn.Sequential(*layers, nn.AdaptiveAvgPool2d((3,5)),nn.Flatten())
        self.project = nn.Sequential(nn.Linear(80*3*5,width),nn.LayerNorm(width),nn.GELU())
        self.temporal = nn.ModuleList(ResidualTemporal(width,d) for d in (1,2,4))
        self.sequence = nn.GRU(width,hidden,num_layers=2,batch_first=True,
                               bidirectional=True,dropout=.1)
        self.output = nn.Linear(hidden*2,len(VOCAB))

    def encode(self, video, lengths):
        b,t,c,h,w = video.shape
        valid = (torch.arange(t,device=video.device)[None,:] < lengths.to(video.device)[:,None]).unsqueeze(-1)
        delta = torch.cat((torch.zeros_like(video[:,:1]),video[:,1:]-video[:,:-1]),1)
        x = torch.cat((video,delta),2).reshape(b*t,2,h,w)
        x = self.project(self.spatial(x)).reshape(b,t,-1)*valid
        for layer in self.temporal:
            x = layer(x,valid)
        x = pack_padded_sequence(x,lengths.cpu(),batch_first=True,enforce_sorted=False)
        x,_ = self.sequence(x)
        x,_ = pad_packed_sequence(x,batch_first=True,total_length=t)
        return x

    def forward(self,video,lengths):
        return self.output(self.encode(video,lengths))
