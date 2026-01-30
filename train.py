# train.py

import sentencepiece as spm
from nanoGPT import NanoGPT
import torch
import pandas as pd
from config import Config

# Load tokenizer
sp = spm.SentencePieceProcessor()
sp.load('pangcah_tokeniser.model')

with open("pangcah.train", "r") as f:
    train_text = f.read()

with open("pangcah.valid", "r") as f:
    valid_text = f.read()

train_data = torch.tensor(sp.encode(train_text), dtype=torch.long)
valid_data = torch.tensor(sp.encode(valid_text), dtype=torch.long)

def get_batch(split):
    if split == "train":
        data = train_data
    else:
        data = valid_data
    # get batch_size random starting positions
    # Output as (batch, ) because pytorch always outputs value as tensors
    # torch.randint is faster and more idiomatic for PyTorch!
    boundary = torch.randint(0, len(data) - Config.context_window, (Config.batch,))
    sequences = torch.stack([data[i:i + Config.context_window] for i in boundary])
    predicted_sequences = torch.stack([data[i + 1:i + Config.context_window + 1] for i in boundary])

    sequences = sequences.to(Config.device)
    predicted_sequences = predicted_sequences.to(Config.device)
    
    return sequences, predicted_sequences

@torch.no_grad()
def estimate_loss(model):
    model.eval()
    out = {}
    for split in ["train", "valid"]:
        losses = torch.zeros(Config.eval_iter)
        for iter in range(Config.eval_iter):
            current, next = get_batch(split)
            logits, loss = model(current, next)
            losses[iter] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out
    
    
def train():
    model = NanoGPT()
    model.to(Config.device)

    optimiser = torch.optim.AdamW(model.parameters(), lr=Config.adam_lr)

    for i in range(Config.max_steps):
        current, next = get_batch("train")

        if i % 100 == 0:
            losses = estimate_loss(model)
            print(f"step {i}: train loss {losses['train']:.4f}, val loss {losses['valid']:.4f}")

        logit, loss = model(current, next)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        optimiser.step()

    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimiser.state_dict(),
    }, 'nanogpt_model.pt')
    print("Model saved to nanogpt_model.pt")


if __name__ == "__main__":
    train()
