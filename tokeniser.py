# tokeniser.py
import pandas as pd
import sentencepiece as spm
from config import Config

df = pd.read_csv("amis-english-processed.csv")
pangcah_corpus = "\n".join(df["Amis"].dropna())

with open("pangcah_corpus.txt", "w") as f:
    f.write(pangcah_corpus)

spm.SentencePieceTrainer.train(input='pangcah_corpus.txt', model_prefix='pangcah_tokeniser', vocab_size=Config.vocab_size, character_coverage=Config.character_coverage)
print("Tokenizer saved as pangcah_tokenizer.model")

