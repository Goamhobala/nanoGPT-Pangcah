# nanoGPT.py
import torch
from torch import nn
from components import Block
import pandas as pd
from config import Config
import sentencepiece as spm


class NanoGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.word_embedding = nn.Embedding(Config.vocab_size, Config.channel)
        self.position_embedding = nn.Embedding(Config.context_window, Config.channel)
        self.blocks = nn.Sequential(*[Block(Config.channel, Config.context_window, Config.head_size, Config.head_count, Config.ffn_dimension, Config.dropout) for _ in range(Config.block_count)])
        self.layernorm = nn.LayerNorm(Config.channel)
        self.lmhead = nn.Linear(Config.channel, Config.vocab_size) # map the embeddings back to vocabulary space
        
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def forward(self, idx, targets=None):
        batch, context_window = idx.shape
        token_embed = self.word_embedding(idx)
        position_embed = self.position_embedding(torch.arange(context_window, device=idx.device))
        x = token_embed + position_embed
        x = self.blocks(x)
        x = self.layernorm(x)
        logits = self.lmhead(x)
        if targets is None:
            # Not training
            loss = None
        else:
            # Reshaping to use CrossEntropyLoss
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = nn.CrossEntropyLoss()(logits, targets)
        return logits, loss
        
        
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cropped = idx[:, -Config.context_window:]
            logits, loss = self(idx_cropped)
            
            # Focus on last time step only
            logits = logits[:,-1,:]
            probabilities = torch.softmax(logits, dim=-1)
            
            # Sample from the distribution
            idx_next = torch.multinomial(probabilities, num_samples=1)
            
            # (B, T+1)
            idx = torch.cat((idx, idx_next), dim=1) 
        return idx
