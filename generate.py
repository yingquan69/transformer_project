import torch
import torch.nn.functional as F

from model import MiniGPT
from dataset import decode, vocab_size

# print("vocab_size=",vocab_size)

device="cuda"

model = MiniGPT(vocab_size,128,64,4,4).to(device)

model.load_state_dict(torch.load("model.pt"))

model.eval()



#超参数
block_size=64
top_k=20
# temperature=0.8

context = torch.zeros((1,1),dtype=torch.long).to(device)

cache_k=None
cache_v=None
past_kvs = None

print("以下为输出结果")
with torch.no_grad():
    for _ in range(500):

        # context_cond = context[:,-block_size:] if past_kvs is None else context[:, -1:]
        # 如果有 cache，只传最后一个 token；如果没有（第一次），传初始 context
        if cache_k is None:
            context_cond = context[:, -block_size:]
        else:
            context_cond = context[:, -1:] # 极大地节省计算量
        
        logits,past_kvs = model(context_cond, past_kvs)

        logits = logits[:,-1,:]
        
        #temperature
        # logits = logits / temperature
        #top_k
        if top_k is not None:
            v, _ = torch.topk(logits, top_k)
            logits[logits < v[:, [-1]]] = -float("Inf")
        

        probs = F.softmax(logits,dim=-1)
        
        # print("logits shape:", logits.shape)
        # print("probs shape:", probs.shape)
        # print("max prob index:", torch.argmax(probs))

        idx = torch.multinomial(probs,1)

        context = torch.cat((context,idx),dim=1)
        # print(decode([idx.item()]), end='', flush=True)

print(decode(context[0].tolist()))
