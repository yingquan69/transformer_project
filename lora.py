import torch
import torch.nn as nn


class LoRALinear(nn.Module):

    def __init__(self, in_features, out_features, r=4, alpha=1):

        super().__init__()

        self.linear = nn.Linear(in_features, out_features)

        # LoRA 参数
        self.r = r
        self.alpha = alpha

        self.lora_A = nn.Linear(in_features, r, bias=False)
        self.lora_B = nn.Linear(r, out_features, bias=False)

        # 初始化
        nn.init.normal_(self.lora_A.weight, std=0.01)
        nn.init.zeros_(self.lora_B.weight)

        # scale
        self.scaling = alpha / r

    def forward(self, x):

        original = self.linear(x)  #原来的wx

        lora = self.lora_B(self.lora_A(x)) * self.scaling  #BAx

        return original + lora