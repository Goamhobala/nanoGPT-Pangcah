# train.py

import sentencepiece as spm
from nanoGPT import NanoGPT
import torch
import pandas as pd
from config import Config

device = 'cuda' if torch.cuda.is_available() else 'cpu'

def get_batch(data):
    # get an integer between 0 and data length - context_window (to avoid out of bounds)
    # Output as (context_window, ) because pytorch always outputs value as tensors
    # torch.randint is faster and more idiomatic for PyTorch!
    boundary = torch.randint(0, len(data) - config.context_window, (config.context_window,))
    sequence = torch.stack([data[i] for i in range(boundary, boundary + config.context_window)])
    predicted = torch.stack([data[j] for j in range(boundary + 1, boundary + config.context_window + 1 )])
    
    sequence = sequence.to(device)
    predicted = predicted.to(device)
    
    return sequence, predicted

@torch.no_grad()
def estimate_loss(train, valid):
    model.eval()
    out = {}
    for split in [train, valid]:
        losses = torch.zeros(Config.eval_iter)
        for iter in Config.eval_iter:
            current, next = get_batch(split)
            logits, loss = model(current, next)
            losses[iter] = loss.item()
        out[split] = losses.mean()
    return out
    
    
def train():
    model = NanoGPT()
    spm.load_model(model_file='tokenizer.model')
    text = ""
    with open("pangcah.train", "r") as f:
        train = f.read()

    with open("pangcah.valid", "r") as f:
        valid = f.read()
    
    train = sp.encode(train)
    valid = sp.encode(valid)
    
    optimiser = torch.optim.AdamW(model.parameters(), lr=Config.adam_lr)
    
    
    for i in range(config.max_steps):
        current, next= get_batch("train")
        current = current.to(device)
        next = next.to(device)

        if i % 100 == 0:
            loss = estimate_loss()
            print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
        
        logit, loss = model(current, next)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        optimiser.step()
    
    