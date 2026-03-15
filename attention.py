import torch
import torch.nn as nn
import torch.nn.functional as F

class SelfAttention(nn.Module):

    def __init__(self, embed_size):
        super().__init__()

        self.query = nn.Linear(embed_size, embed_size)
        self.key = nn.Linear(embed_size, embed_size)
        self.value = nn.Linear(embed_size, embed_size)

    def forward(self, x):

        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        scores = Q @ K.transpose(-2, -1)

        scores = scores / (x.size(-1) ** 0.5)

        attn = F.softmax(scores, dim=-1)

        out = attn @ V

        return out
    
# x = torch.randn(4,8)

# attn = SelfAttention(8)

# out = attn(x)

# print(out.shape)