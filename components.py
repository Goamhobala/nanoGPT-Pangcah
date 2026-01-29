# components.py
class Transformer

class Block(nn.Module):
    def __init__(self, channel:int, context_window:int, head_size:int, head_count:int, ffn_dimension:int, dropout:float=0):
        super().__init__()
        self.multihead_attention = MultiHeadAttention(channel, context_window, head_size, head_count, dropout)
        self.feed_forward = FeedForward(channel, ffn_dimension, dropout)
        self.layer_norm1 = nn.LayerNorm(channel)
        self.layer_norm2 = nn.LayerNorm(channel)

    def forward(self, X):
        """
            t1 = LayerNorm(X)
            t2 = MultiHeadAttention(t1)
            t3 = t2 + X
            t4 = LayerNorm(t3)
            t5 = FeedForward(t4)
            t6 = t5 + t3
        """
        t2 = X + self.multihead_attention(self.layer_norm1(X))
        t6 = t2 + self.layer_norm2(self.feed_forward(X))
        return t6
        
        

class MultiHeadAttention(nn.Module):
    def __init__ (self, channel:int, context_window:int, head_size:int, head_count:int, dropout:float=0):
        super().__init__()
        self.heads = nn.ModuleList([Head(channel, head_size, context_window, dropout) for _ in range(head_count)])
        self.project = nn.Linear(head_size * head_count, channel)
        self.dropout = nn.Dropout(dropout)
    def forward(self, X):
        out = torch.cat([head(X) for head in self.heads], dim=-1)
        out = self.dropout(self.project(out))
        return out
    


class FeedForward(nn.Module):
    def __init__(self, channel:int, ffn_dimension:int, dropout:float=0) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(channel, ffn_dimension),
            nn.ReLU(),
            nn.Linear(ffn_dimension, channel),
            nn.Dropout(dropout)
            )
    
    def forward(self, X):
        return self.net(X)
    
        

class Head(nn.Module):
    def __init__(self, channel:int, head_size:int, context_window:int, dropout:float=0):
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
    
    