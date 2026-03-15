import torch
import torch.nn as nn
from multihead import MultiHeadAttention

class TransformerBlock(nn.Module):

    def __init__(self, embed_size, heads):

        super().__init__()

        self.ln1 = nn.LayerNorm(embed_size)
        self.attn = MultiHeadAttention(embed_size, heads)

        self.ln2 = nn.LayerNorm(embed_size)

        self.mlp = nn.Sequential(
            nn.Linear(embed_size, 4 * embed_size),
            nn.GELU(),
            nn.Linear(4 * embed_size, embed_size)
        )

    def forward(self, x,cache_k=None,cache_v=None):
        
        attn_out,nk,nv = self.attn(self.ln1(x),cache_k=cache_k,cache_v=cache_v)

        x = x + attn_out

        x = x + self.mlp(self.ln2(x))

        return x,nk,nv
# x = torch.randn(2,8,64)

# block = TransformerBlock(64,4)

# y = block(x)

# print(y.shape)