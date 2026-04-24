import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
import ctypes
import os
import time

class DepthWiseLoRA(nn.Module):
    def __init__(self, hidden_size, max_loops, rank=16):
        super().__init__()
        self.lora_A = nn.ParameterList([nn.Parameter(torch.randn(hidden_size, rank) * 0.02) for _ in range(max_loops)])
        self.lora_B = nn.ParameterList([nn.Parameter(torch.zeros(rank, hidden_size)) for _ in range(max_loops)])
        
    def forward(self, x, loop_idx):
        idx = loop_idx.item()
        a = self.lora_A[idx]
        b = self.lora_B[idx]
        return x @ a @ b

class MythosQwenRecurrentBlockLoRA(nn.Module):
    def __init__(self, qwen_block, max_loops=5):
        super().__init__()
        self.transformer = qwen_block
        self.max_loops = max_loops
        self.hidden_size = qwen_block.hidden_size
        
        self.log_A = nn.Parameter(torch.randn(self.hidden_size) * 0.001)
        self.dt = nn.Parameter(torch.tensor([0.01]))
        self.B = nn.Parameter(torch.randn(self.hidden_size) * 0.001)
        
        self.loop_embedding = nn.Embedding(max_loops, self.hidden_size)
        nn.init.normal_(self.loop_embedding.weight, mean=0.0, std=0.01)
        
        self.depth_lora = DepthWiseLoRA(self.hidden_size, max_loops, rank=16)
        
    def forward(self, hidden_states, attention_mask=None, position_ids=None, position_embeddings=None):
        e = hidden_states
        h_t = e
        A_discrete = torch.exp(-self.dt * torch.exp(self.log_A))
        
        for t in range(self.max_loops):
            loop_idx = torch.tensor([t], device=e.device)
            loop_emb = self.loop_embedding(loop_idx).unsqueeze(0)
            
            out = self.transformer(h_t + loop_emb, attention_mask=attention_mask, position_ids=position_ids, position_embeddings=position_embeddings)
            trans_out = out[0] if isinstance(out, tuple) else out
            
            trans_out = trans_out + self.depth_lora(trans_out, loop_idx)
            h_t = A_discrete * h_t + self.B * e + trans_out
            
        return (h_t,)

class MythosCoderLoRA(nn.Module):
    def __init__(self, base_model, prelude_len=4, coda_len=4, max_loops=4):
        super().__init__()
        self.config = base_model.config
        self.embed_tokens = base_model.model.embed_tokens
        self.rotary_emb = base_model.model.rotary_emb
        self.norm = base_model.model.norm
        self.lm_head = base_model.lm_head
        
        layers = base_model.model.layers
        self.prelude = nn.ModuleList([layers[i] for i in range(prelude_len)])
        self.recurrent = MythosQwenRecurrentBlockLoRA(layers[prelude_len], max_loops=max_loops)
        self.coda = nn.ModuleList([layers[i] for i in range(len(layers) - coda_len, len(layers))])
        
    def forward(self, input_ids, attention_mask=None, labels=None):
        x = self.embed_tokens(input_ids)
        
        position_ids = torch.arange(input_ids.size(1), dtype=torch.long, device=input_ids.device).unsqueeze(0)
        position_embeddings = self.rotary_emb(x, position_ids)
        
        for layer in self.prelude:
            out = layer(x, attention_mask=attention_mask, position_ids=position_ids, position_embeddings=position_embeddings)
            x = out[0] if isinstance(out, tuple) else out
            
        out = self.recurrent(x, attention_mask=attention_mask, position_ids=position_ids, position_embeddings=position_embeddings)
        x = out[0] if isinstance(out, tuple) else out
        
        for layer in self.coda:
            out = layer(x, attention_mask=attention_mask, position_ids=position_ids, position_embeddings=position_embeddings)
            x = out[0] if isinstance(out, tuple) else out
            
        x = self.norm(x)
        logits = self.lm_head(x)
        
        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
            
        return (loss, logits) if loss is not None else logits

# --- HOCR Optimizer Wrapper ---
from torch.optim.optimizer import Optimizer
class HOCROptimizer(Optimizer):
    def __init__(self, params, lr=1e-3, beta1=0.9, beta2=0.999, weight_decay=0.01, eps=1e-8):
        defaults = dict(lr=lr, beta1=beta1, beta2=beta2, weight_decay=weight_decay, eps=eps)
        super(HOCROptimizer, self).__init__(params, defaults)
        
        dll_path = r"C:\RustBuild\release\hocr_lib.dll"
        self.lib = ctypes.CDLL(dll_path)
        
        self.lib.hocr_new.argtypes = [ctypes.c_float]*5
        self.lib.hocr_new.restype = ctypes.c_void_p
        self.lib.state_new.argtypes = [ctypes.c_size_t]
        self.lib.state_new.restype = ctypes.c_void_p
        self.lib.hocr_step.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), 
            ctypes.c_void_p, ctypes.c_size_t
        ]
        
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            if 'hocr_ptr' not in group:
                group['hocr_ptr'] = self.lib.hocr_new(group['lr'], group['beta1'], group['beta2'], group['weight_decay'], group['eps'])
            for p in group['params']:
                if p.grad is None: continue
                grad = p.grad.data
                state = self.state[p]
                
                flat_p = p.data.view(-1)
                flat_g = grad.view(-1)
                size = flat_p.numel()
                if 'state_ptr' not in state:
                    state['state_ptr'] = self.lib.state_new(size)
                
                cpu_p = flat_p.cpu() if flat_p.device.type != 'cpu' else flat_p
                cpu_g = flat_g.cpu() if flat_g.device.type != 'cpu' else flat_g
                
                ptr_p = cpu_p.data_ptr()
                ptr_g = cpu_g.data_ptr()
                
                c_p = ctypes.cast(ptr_p, ctypes.POINTER(ctypes.c_float))
                c_g = ctypes.cast(ptr_g, ctypes.POINTER(ctypes.c_float))
                
                self.lib.hocr_step(group['hocr_ptr'], c_p, c_g, state['state_ptr'], size)
                
                if p.device.type != 'cpu':
                    p.data.copy_(cpu_p.view(p.shape))
        return loss

def run_tests():
    print("Initializing Coder Proxy Model for Gemma E4B class architectures...")
    model_id = "Qwen/Qwen2.5-Coder-1.5B"
    print(f"Loading Base Coder Model: {model_id} (Fits beautifully in RTX 3080)...")
    
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    # Move to GPU if available
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base_model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32).to(device)
    
    print("Architecting MythosCoder with Recurrent Depth...")
    mythos_model = MythosCoderLoRA(base_model, prelude_len=4, coda_len=4, max_loops=4).to(device)
    
    for param in mythos_model.parameters(): param.requires_grad = False
    mythos_model.recurrent.log_A.requires_grad = True
    mythos_model.recurrent.dt.requires_grad = True
    mythos_model.recurrent.B.requires_grad = True
    mythos_model.recurrent.loop_embedding.weight.requires_grad = True
    for param in mythos_model.recurrent.depth_lora.parameters(): param.requires_grad = True
        
    print("\n--- Training on Code Data using HOMEMADE HOCR OPTIMIZER ---")
    training_data = """
def fibonacci(n):
    if n <= 0:
        return []
    elif n == 1:
        return [0]
    result = [0, 1]
    for i in range(2, n):
        result.append(result[i-1] + result[i-2])
    return result

def is_prime(num):
    if num <= 1:
        return False
    for i in range(2, int(num**0.5) + 1):
        if num % i == 0:
            return False
    return True
"""
    inputs = tokenizer(training_data, return_tensors="pt").input_ids.to(device)
    
    # Initialize our homemade Rust CPU-bound optimizer
    optimizer = HOCROptimizer(filter(lambda p: p.requires_grad, mythos_model.parameters()), lr=1e-4)
    
    mythos_model.train()
    epochs = 40
    for epoch in range(epochs):
        optimizer.zero_grad()
        loss, _ = mythos_model(inputs, labels=inputs)
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 10 == 0:
            print(f"HOCR Step {epoch+1}/{epochs} | Loss: {loss.item():.4f}")
            
    print("\n--- Unseen Coding Performance Evaluation ---")
    mythos_model.eval()
    
    prompts = [
        "def factorial(n):\n    \"\"\"Computes the factorial of a number n\"\"\"\n   ",
        "def reverse_string(s):\n    \"\"\"Returns the reversed string\"\"\"\n   ",
    ]
    
    for i, prompt in enumerate(prompts):
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
        
        # Base Model Generation
        base_out = base_model.generate(input_ids, max_new_tokens=40, do_sample=False)
        base_text = tokenizer.decode(base_out[0], skip_special_tokens=True)
        
        # Mythos Generation
        mythos_ids = input_ids.clone()
        with torch.no_grad():
            for _ in range(40):
                logits = mythos_model(mythos_ids)
                next_token = torch.argmax(logits[:, -1, :], dim=-1).unsqueeze(-1)
                mythos_ids = torch.cat([mythos_ids, next_token], dim=-1)
                if next_token.item() == tokenizer.eos_token_id: 
                    # If it outputs EOS immediately, force it to continue by ignoring it once
                    if mythos_ids.size(1) - input_ids.size(1) > 5:
                        break
        mythos_text = tokenizer.decode(mythos_ids[0], skip_special_tokens=True)
        
        print(f"\n======================================")
        print(f"TEST {i+1}: {prompt.strip()}")
        print(f"======================================")
        print(f"[BASE CODER MODEL]:\n{base_text.replace(prompt, '').strip()}")
        print(f"\n--------------------------------------")
        print(f"[MYTHOS-CODER (HOCR Aligned)]:\n{mythos_text.replace(prompt, '').strip()}")

if __name__ == "__main__":
    run_tests()
