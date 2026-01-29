from dataclasses import dataclass

@dataclass
class Config:
    channel: int = 1024
    context_window: int = 512
    dropout: float = 0.2
    head_size: int = 64
    head_count: int = 8
    ffn_dimension: int = 2048
    vocab_size: int = 10000
    block_count: int = 2
