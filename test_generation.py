import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import time
import math

class MythosRecurrentBlock(nn.Module):
    """
    Adapts a standard GPT-2 block into a Mythos Looped Recurrent Block.
    """
    def __init__(self, gpt2_block, max_loops=5):
        super().__init__()
        self.transformer = gpt2_block
        self.max_loops = max_loops
        self.hidden_size = gpt2_block.ln_1.normalized_shape[0]
        
        # Stability params - initialized very small so it doesn't instantly explode zero-shot
        self.log_A = nn.Parameter(torch.randn(self.hidden_size) * 0.001)
        self.dt = nn.Parameter(torch.tensor([0.01]))
        self.B = nn.Parameter(torch.randn(self.hidden_size) * 0.001)
        
        # Loop embeddings
        self.loop_embedding = nn.Embedding(max_loops, self.hidden_size)
        # Initialize small so it minimally disrupts zero-shot weights
        nn.init.normal_(self.loop_embedding.weight, mean=0.0, std=0.01)
        
    def forward(self, hidden_states, attention_mask=None):
        e = hidden_states
        h_t = e
        A_discrete = torch.exp(-self.dt * torch.exp(self.log_A))
        
        for t in range(self.max_loops):
            loop_idx = torch.tensor([t], device=e.device)
            loop_emb = self.loop_embedding(loop_idx).unsqueeze(0)
            

            
            transformer_input = h_t + loop_emb
            
            # Forward pass through the standard transformer block
            out = self.transformer(transformer_input, attention_mask=attention_mask)
            trans_out = out[0] if isinstance(out, tuple) else out
            
            # Recurrent update
            h_t = A_discrete * h_t + self.B * e + trans_out
            
        return (h_t,)

class MythosGPT2(nn.Module):
    """
    Spliced Architecture: GPT2 embeddings + 4 layer Prelude + 1 Looped Block + 4 layer Coda
    """
    def __init__(self, base_model, prelude_len=4, coda_len=4, max_loops=3):
        super().__init__()
        self.config = base_model.config
        self.transformer = base_model.transformer
        self.lm_head = base_model.lm_head
        
        # Keep 0-3 as prelude, 8-11 as coda.
        # Layer 5 will be the recurrent block.
        self.prelude = nn.ModuleList([self.transformer.h[i] for i in range(prelude_len)])
        self.recurrent = MythosRecurrentBlock(self.transformer.h[prelude_len], max_loops=max_loops)
        self.coda = nn.ModuleList([self.transformer.h[i] for i in range(12 - coda_len, 12)])
        
    def forward(self, input_ids, attention_mask=None):
        x = self.transformer.wte(input_ids) + self.transformer.wpe(torch.arange(input_ids.size(1), device=input_ids.device).unsqueeze(0))
        x = self.transformer.drop(x)
        
        for layer in self.prelude:
            out = layer(x, attention_mask=attention_mask)
            x = out[0] if isinstance(out, tuple) else out
            
        out = self.recurrent(x, attention_mask=attention_mask)
        x = out[0] if isinstance(out, tuple) else out
        
        for layer in self.coda:
            out = layer(x, attention_mask=attention_mask)
            x = out[0] if isinstance(out, tuple) else out
            
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)
        return logits

    def generate(self, input_ids, max_length=50):
        # Simple greedy generation
        self.eval()
        with torch.no_grad():
            for _ in range(max_length - input_ids.size(1)):
                logits = self(input_ids)
                next_token_logits = logits[:, -1, :]
                next_token = torch.argmax(next_token_logits, dim=-1).unsqueeze(-1)
                input_ids = torch.cat([input_ids, next_token], dim=-1)
        return input_ids

def run_tests():
    print("Loading Standard GPT-2...")
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    base_model = GPT2LMHeadModel.from_pretrained("gpt2")
    
    print("Architecting Mythos-GPT2 via Weight Splicing...")
    # 4 layers prelude, 1 layer looped 3 times, 4 layers coda
    mythos_model = MythosGPT2(base_model, prelude_len=4, coda_len=4, max_loops=3)
    
    prompts = [
        "The future of artificial intelligence is",
        "When designing a neural network, one must consider",
    ]
    
    print("\nStarting generation tests...")
    
    for i, prompt in enumerate(prompts):
        inputs = tokenizer(prompt, return_tensors="pt").input_ids
        
        # GPT-2 standard generation
        t0 = time.time()
        base_out = base_model.generate(inputs, max_length=40, do_sample=False, pad_token_id=tokenizer.eos_token_id)
        gpt2_time = time.time() - t0
        gpt2_text = tokenizer.decode(base_out[0], skip_special_tokens=True)
        
        # Mythos generation
        t0 = time.time()
        mythos_out = mythos_model.generate(inputs, max_length=40)
        mythos_time = time.time() - t0
        mythos_text = tokenizer.decode(mythos_out[0], skip_special_tokens=True)
        
        print(f"RES|{i}|{gpt2_time:.2f}|{mythos_time:.2f}|{gpt2_text.replace(chr(10), ' ')}|{mythos_text.replace(chr(10), ' ')}")

if __name__ == "__main__":
    run_tests()
