import torch
from transformers import GPT2LMHeadModel
model = GPT2LMHeadModel.from_pretrained("gpt2")
block = model.transformer.h[4]

hidden_states = torch.randn(1, 5, 768)
loop_emb = torch.randn(1, 1, 768)

transformer_input = hidden_states + loop_emb
print("Input shape:", transformer_input.shape)

try:
    out = block(transformer_input)
    print("out type:", type(out))
    print("out len:", len(out))
    for i, x in enumerate(out):
        if hasattr(x, "shape"):
            print(f"out[{i}] shape:", x.shape)
        else:
            print(f"out[{i}] type:", type(x))
except Exception as e:
    print("Error:", e)
