import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from lora import LoRALinear

class MultiHeadAttention(nn.Module):

    def __init__(self, embed_size, heads):
        super().__init__()

        assert embed_size % heads == 0, "Embedding size must be divisible by heads"
        
        self.embed_size = embed_size
        self.heads = heads
        self.head_dim = embed_size // heads

        self.qkv = LoRALinear(embed_size, embed_size * 3)
        self.fc = LoRALinear(embed_size, embed_size)
        
        # 假设最大序列长度为1024  buffer（不参与梯度更新）
        self.register_buffer("mask", torch.tril(torch.ones(1024, 1024)).view(1,1,1024,1024))

    def forward(self, x,cache_k=None,cache_v=None):
        

        B, T, C = x.shape
        
        qkv = self.qkv(x)#（B,T,3*C)

        qkv = qkv.reshape(B, T, 3, self.heads, self.head_dim)

        # 调整维度顺序，把 '3' 提到最前面，把 'heads' 提到 batch 后面方便并行计算
        qkv = qkv.permute(2,0,3,1,4)
        # 3,B,HEADS,T,DIM
        

        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # 获取之前缓存的序列长度
        past_length = cache_k.size(2) if cache_k is not None else 0
        current_length = past_length + T
        
        if cache_k is not None:
            k = torch.cat([cache_k, k], dim=2)
            v = torch.cat([cache_v, v], dim=2)
        
        
        # 计算注意力分数 (Attention Scores)
        # (B, H, T, d) @ (B, H, d, T) -> (B, H, T, T)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        
        # 只取当前序列长度 T 对应的左上角部分
        # att = att.masked_fill(self.mask[:,:,:T,:T] == 0, float('-inf'))
        
        # 修正后的 Mask 逻辑
        if cache_k is None:
            # Prefill 阶段（全量并行计算），使用因果掩码
            att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float('-inf'))
        else:
            # Decoding 阶段（T=1），新词能看到过去所有词，无需 Mask
            # 或者根据具体需求处理相对位置 Mask
            pass
        
        att = F.softmax(att, dim=-1)
        
        # 加权求和得到输出
        # (B, H, T, T) @ (B, H, T, d) -> (B, H, T, d)
        out = att @ v

        # 合并多头 (Concatenate)
        # 先转置回 (B, T, H, d)，注意必须调用 .contiguous() 才能执行 reshape
        # 把最后两个维度拼回去 (B, T, C)
        # 最后输出投影

        out = out.transpose(1,2).contiguous()

        out = out.reshape(B, T, C)

        out = self.fc(out)

        return out,k,v