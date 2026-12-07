from __future__ import annotations
import torch
import torch.nn as nn
from .model import mlp


class SeqBaseline(nn.Module):
    def parameter_groups(self): return list(self.parameters()),[],[]


class RNNBaseline(SeqBaseline):
    def __init__(self,input_dim,history,horizon,hidden=64,kind='gru'):
        super().__init__(); self.H=horizon
        rnn_cls=nn.GRU if kind=='gru' else nn.LSTM
        self.rnn=rnn_cls(input_dim+1,hidden,batch_first=True)
        self.future=nn.GRU(input_dim,hidden,batch_first=True)
        self.head=nn.Linear(hidden,1)
    def forward(self,past_u,past_y,future_u):
        _,h=self.rnn(torch.cat([past_u,past_y],-1))
        if isinstance(h,tuple): h=h[0]
        out,_=self.future(future_u,h)
        return self.head(out), {'controls':torch.zeros(past_u.shape[0],past_u.shape[1],1,device=past_u.device),'history_pred':past_y}


class MLPBaseline(SeqBaseline):
    def __init__(self,input_dim,history,horizon,hidden=128):
        super().__init__(); self.H=horizon
        self.net=mlp(history*(input_dim+1)+horizon*input_dim,hidden,horizon,3)
    def forward(self,past_u,past_y,future_u):
        x=torch.cat([past_u.reshape(past_u.shape[0],-1),past_y.reshape(past_y.shape[0],-1),future_u.reshape(future_u.shape[0],-1)],-1)
        return self.net(x).unsqueeze(-1), {'controls':torch.zeros(past_u.shape[0],past_u.shape[1],1,device=x.device),'history_pred':past_y}


class TCNBaseline(SeqBaseline):
    def __init__(self,input_dim,history,horizon,hidden=64):
        super().__init__(); self.H=horizon
        self.conv=nn.Sequential(nn.Conv1d(input_dim+1,hidden,3,padding=2,dilation=1),nn.ReLU(),nn.Conv1d(hidden,hidden,3,padding=4,dilation=2),nn.ReLU())
        self.future=mlp(hidden+horizon*input_dim,hidden,horizon,2)
    def forward(self,past_u,past_y,future_u):
        x=torch.cat([past_u,past_y],-1).transpose(1,2); h=self.conv(x)[:,:,-1]
        p=self.future(torch.cat([h,future_u.reshape(future_u.shape[0],-1)],-1)).unsqueeze(-1)
        return p, {'controls':torch.zeros(past_u.shape[0],past_u.shape[1],1,device=x.device),'history_pred':past_y}


class TransformerBaseline(SeqBaseline):
    def __init__(self,input_dim,history,horizon,hidden=64,heads=4):
        super().__init__(); self.H=horizon
        self.pin=nn.Linear(input_dim+1,hidden); self.fin=nn.Linear(input_dim,hidden)
        enc=nn.TransformerEncoderLayer(hidden,heads,hidden*2,batch_first=True)
        self.enc=nn.TransformerEncoder(enc,2)
        self.dec=nn.TransformerDecoder(nn.TransformerDecoderLayer(hidden,heads,hidden*2,batch_first=True),2)
        self.head=nn.Linear(hidden,1)
    def forward(self,past_u,past_y,future_u):
        mem=self.enc(self.pin(torch.cat([past_u,past_y],-1)))
        q=self.fin(future_u); out=self.dec(q,mem)
        return self.head(out), {'controls':torch.zeros(past_u.shape[0],past_u.shape[1],1,device=past_u.device),'history_pred':past_y}


def build_baseline(name,input_dim,history,horizon,hidden=64):
    if name=='gru': return RNNBaseline(input_dim,history,horizon,hidden,'gru')
    if name=='lstm': return RNNBaseline(input_dim,history,horizon,hidden,'lstm')
    if name=='mlp': return MLPBaseline(input_dim,history,horizon,max(hidden,128))
    if name=='tcn': return TCNBaseline(input_dim,history,horizon,hidden)
    if name=='transformer': return TransformerBaseline(input_dim,history,horizon,hidden)
    raise ValueError(name)
