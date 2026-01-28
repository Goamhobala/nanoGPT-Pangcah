# nanoGPT.py
from multiprocessing import context
from test import context_window, head_size
import torch
from torch import nn

channel = 1024
context_window = 512
dropout = 0.2
head_size = 64
ffn_dimension = 2048

class MultiHeadAttention(nn.Module):
    pass

class FeedForward(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential([
            nn.Linear(channel, ffn_dimension),
            nn.ReLU(),
            nn.Linear(ffn_dimension, channel),
            nn.Dropout(dropout),
        ])
    
    def forward(self, X):
        return self.net(X)
        

class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.head_size = head_size
        self.query = nn.Linear(channel, head_size, bias=False)
        self.key = nn.Linear(channel, head_size, bias=False)
        self.value = nn.Linear(channel, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(context_window, context_window)))
        self.dropout = nn.Dropout(dropout)
        
        
    def forward(self, X):
        # X is batch_size x context_window x channel
        # Q, K, V are batch_size x context_window x head_size
        Q = self.query(X) 
        K = self.key(X)
        V = self.value(X)
        # S and A are batch_size x context_window x context_window
        S = Q @ K.transpose(1,2) / (self.head_size ** 0.5)
        S.masked_fill_(self.tril == 0, float('-inf'))
        A = torch.softmax(S, dim=-1)
        A = self.dropout(A)
        # H is batch_size x context_window x head_size
        H = A @ V
        
        return H
    