import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from block import TransformerBlock

class GPTEmbedding(nn.Module):

    def __init__(self, vocab_size, block_size, n_embd):

        super().__init__()

        self.token_embedding = nn.Embedding(vocab_size, n_embd)

        self.position_embedding = nn.Embedding(block_size, n_embd)

    def forward(self, x):

        B, T = x.shape

        token_emb = self.token_embedding(x)

        positions = torch.arange(T, device=x.device)

        pos_emb = self.position_embedding(positions)

        return token_emb + pos_emb

class CausalSelfAttention(nn.Module):

    def __init__(self, n_embd, block_size):

        super().__init__()

        self.key = nn.Linear(n_embd, n_embd)
        self.query = nn.Linear(n_embd, n_embd)
        self.value = nn.Linear(n_embd, n_embd)

        self.register_buffer(
            "mask",
            torch.tril(torch.ones(block_size, block_size))
        )

    def forward(self, x):

        B, T, C = x.shape

        k = self.key(x)
        q = self.query(x)
        v = self.value(x)

        att = (q @ k.transpose(-2,-1)) / math.sqrt(C)

        att = att.masked_fill(self.mask[:T,:T] == 0, float('-inf'))

        att = F.softmax(att, dim=-1)

        y = att @ v

        return y

class MultiHeadAttention(nn.Module):

    def __init__(self, n_embd, n_head, block_size):

        super().__init__()

        self.n_head = n_head
        self.head_dim = n_embd // n_head

        self.key = nn.Linear(n_embd, n_embd)
        self.query = nn.Linear(n_embd, n_embd)
        self.value = nn.Linear(n_embd, n_embd)

        self.proj = nn.Linear(n_embd, n_embd)

        self.register_buffer(
            "mask",
            torch.tril(torch.ones(block_size, block_size))
        )

    def forward(self, x):

        B, T, C = x.shape

        k = self.key(x)
        q = self.query(x)
        v = self.value(x)

        # reshape
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1,2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1,2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1,2)

        # attention
        att = (q @ k.transpose(-2,-1)) / math.sqrt(self.head_dim)

        att = att.masked_fill(self.mask[:T,:T] == 0, float('-inf'))

        att = F.softmax(att, dim=-1)

        y = att @ v

        # concat heads
        y = y.transpose(1,2).contiguous().view(B,T,C)

        y = self.proj(y)

        return y

class MiniGPT(nn.Module):

    def __init__(self, vocab_size, embed_size, block_size, heads, layers):

        super().__init__()

        self.token_embedding = nn.Embedding(vocab_size, embed_size)
        self.pos_embedding = nn.Embedding(block_size, embed_size)

        # self.blocks = nn.Sequential(
        #     *[TransformerBlock(embed_size, heads) for _ in range(layers)]
        # )
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(embed_size,heads)  for _ in range(layers)
            ]
        )
        
        self.block_size = block_size

        self.ln = nn.LayerNorm(embed_size)

        self.fc = nn.Linear(embed_size, vocab_size)

    def forward(self, x,past_kvs=None):

        B,T = x.shape
        
        # 计算当前位置索引 (处理 KV Cache 推理逻辑)
        # 如果有缓存，说明是在解码，位置要加上之前缓存的长度
        past_length = past_kvs[0][0].size(2) if past_kvs is not None else 0
        pos_idx = torch.arange(past_length, past_length + T, device=x.device) % self.block_size

        # token = self.token_embedding(x)

        # pos = self.pos_embedding(torch.arange(T, device=x.device))
        x = self.token_embedding(x) + self.pos_embedding(pos_idx)

        new_kvs=[]
        for i ,block in enumerate(self.blocks):
            # 获取当前层的缓存
            pk, pv = past_kvs[i] if past_kvs is not None else (None, None)
            x, nk, nv = block(x, pk, pv)
            new_kvs.append((nk, nv)) # 存下这一层新的缓存
        # x = token + pos

        # x = self.blocks(x)

        x = self.ln(x)

        logits = self.fc(x)

        return logits,new_kvs

# model = MiniGPT(
#     vocab_size=1000,
#     embed_size=128,
#     block_size=32,
#     heads=4,
#     layers=2
# )

# x = torch.randint(0,1000,(2,32))

# logits = model(x)

# print(logits.shape)