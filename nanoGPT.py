# nanoGPT.py
import torch
from torch import nn
from components import Block
import pandas as pd
from config import Config

df = pd.read_csv("amis-english-processed.csv")
pangcah_corpus = "\n".join(df["amis"].dropna())






class NanoGPT(nn.Module):
    def __init__(self, config: Config):
        self.word_embedding = nn.Embedding(config.vocab_size, config.channel)
        self.position_embedding = nn.Embedding(config.context_window, config.channel) 
        self.blocks = nn.Sequential(*[Block(config.channel, config.context_window, config.head_size, config.head_count, config.ffn_dimension, config.dropout) for _ in range(config.block_count)])
        self.layernorm = nn.LayerNorm(config.channel)
        self.lmhead = nn.Linear(config.channel, config.vocab_size) # map the embeddings back to vocabulary space
        
    def forward(self, x):
        pass
        