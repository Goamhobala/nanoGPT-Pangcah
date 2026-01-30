from dataclasses import dataclass

@dataclass
class Config:
    channel: int = 10246
    batch: int = 16
    context_window: int = 512
    dropout: float = 0.2
    head_size: int = 64
    head_count: int = 8
    ffn_dimension: int = 2048
    vocab_size: int = 10000
    block_count: int = 2
    character_coverage: float = 1.0
    adam_lr: float = 1e-3
    max_steps: int = 1000
