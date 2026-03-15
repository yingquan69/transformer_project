import torch
import torch.nn as nn
import torch.nn.functional as F

from model import MiniGPT
from dataset import get_batch, vocab_size

device = "cuda" if torch.cuda.is_available() else "cpu"

model = MiniGPT(
    vocab_size=vocab_size,
    embed_size=128,
    block_size=64,
    heads=4,
    layers=4
).to(device)

# 冻结原模型参数，只训练 LoRA
for name, param in model.named_parameters():
    if "lora" not in name:
        param.requires_grad = False
        
# optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
optimizer = torch.optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=3e-4
)

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())

print("Trainable params:", trainable)
print("Total params:", total)
print("Trainable %:", 100 * trainable / total)

max_iters = 20000
eval_interval = 500

for iter in range(max_iters):

    if iter % eval_interval == 0:
        print("step",iter)

    xb,yb = get_batch("train")

    xb = xb.to(device)
    yb = yb.to(device)

    logits,_= model(xb)

    B,T,C = logits.shape

    logits = logits.view(B*T,C)
    yb = yb.view(B*T)

    loss = F.cross_entropy(logits,yb)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if iter % 100 == 0:
        print(loss.item())

#保存模型参数
torch.save(model.state_dict(), "model.pt")