import torch
import torch.nn as nn
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from torch.optim import AdamW

class DepthWiseLoRA(nn.Module):
    """
    Implements a unique LoRA adapter for each loop depth.
    Allows the frozen recurrent block to shift its behavior per iteration without exploding parameters.
    """
    def __init__(self, hidden_size, max_loops, rank=16):
        super().__init__()
        self.max_loops = max_loops
        self.lora_A = nn.ParameterList([nn.Parameter(torch.randn(hidden_size, rank) * 0.02) for _ in range(max_loops)])
        self.lora_B = nn.ParameterList([nn.Parameter(torch.zeros(rank, hidden_size)) for _ in range(max_loops)])
        
    def forward(self, x, loop_idx):
        idx = loop_idx.item()
        # LoRA adaptation: x @ A @ B
        a = self.lora_A[idx]
        b = self.lora_B[idx]
        return x @ a @ b

class MythosRecurrentBlockLoRA(nn.Module):
    def __init__(self, gpt2_block, max_loops=5):
        super().__init__()
        self.transformer = gpt2_block
        self.max_loops = max_loops
        self.hidden_size = gpt2_block.ln_1.normalized_shape[0]
        
        # Stability params
        self.log_A = nn.Parameter(torch.randn(self.hidden_size) * 0.001)
        self.dt = nn.Parameter(torch.tensor([0.01]))
        self.B = nn.Parameter(torch.randn(self.hidden_size) * 0.001)
        
        self.loop_embedding = nn.Embedding(max_loops, self.hidden_size)
        nn.init.normal_(self.loop_embedding.weight, mean=0.0, std=0.01)
        
        # Initialize Depth-Wise LoRA
        self.depth_lora = DepthWiseLoRA(self.hidden_size, max_loops, rank=16)
        
    def forward(self, hidden_states, attention_mask=None):
        e = hidden_states
        h_t = e
        A_discrete = torch.exp(-self.dt * torch.exp(self.log_A))
        
        for t in range(self.max_loops):
            loop_idx = torch.tensor([t], device=e.device)
            loop_emb = self.loop_embedding(loop_idx).unsqueeze(0)
            
            # Forward pass through the base block
            out = self.transformer(h_t + loop_emb, attention_mask=attention_mask)
            trans_out = out[0] if isinstance(out, tuple) else out
            
            # Apply loop-specific LoRA adaptation
            trans_out = trans_out + self.depth_lora(trans_out, loop_idx)
            
            # Recurrent update
            h_t = A_discrete * h_t + self.B * e + trans_out
            
        return (h_t,)

class MythosGPT2LoRA(nn.Module):
    def __init__(self, base_model, prelude_len=4, coda_len=4, max_loops=3):
        super().__init__()
        self.config = base_model.config
        self.transformer = base_model.transformer
        self.lm_head = base_model.lm_head
        
        self.prelude = nn.ModuleList([self.transformer.h[i] for i in range(prelude_len)])
        self.recurrent = MythosRecurrentBlockLoRA(self.transformer.h[prelude_len], max_loops=max_loops)
        self.coda = nn.ModuleList([self.transformer.h[i] for i in range(12 - coda_len, 12)])
        
    def forward(self, input_ids, attention_mask=None, labels=None):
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
        
        loss = None
        if labels is not None:
            # Shift so that tokens < n predict n
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
            
        return (loss, logits) if loss is not None else logits

def prepare_for_mythos_training():
    print("Loading Base GPT-2...")
    base_model = GPT2LMHeadModel.from_pretrained("gpt2")
    
    print("Architecting Mythos with Depth-Wise LoRA...")
    mythos_model = MythosGPT2LoRA(base_model, prelude_len=4, coda_len=4, max_loops=3)
    
    # 1. FREEZE ALL BASE WEIGHTS
    for param in mythos_model.parameters():
        param.requires_grad = False
        
    # 2. UNFREEZE ONLY MYTHOS INJECTION AND LORA PARAMETERS
    mythos_model.recurrent.log_A.requires_grad = True
    mythos_model.recurrent.dt.requires_grad = True
    mythos_model.recurrent.B.requires_grad = True
    mythos_model.recurrent.loop_embedding.weight.requires_grad = True
    
    for param in mythos_model.recurrent.depth_lora.parameters():
        param.requires_grad = True
        
    trainable_params = sum(p.numel() for p in mythos_model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in mythos_model.parameters())
    
    print(f"Total Parameters: {total_params:,}")
    print(f"Trainable Mythos Parameters: {trainable_params:,} ({(trainable_params/total_params)*100:.2f}%)")
    
    return mythos_model

if __name__ == "__main__":
    model = prepare_for_mythos_training()
    print("\nModel is ready for Continuous Depth-Wise Training.")
    print("Run your standard training loop using HuggingFace Trainer or custom PyTorch loops.")
