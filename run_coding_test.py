import torch
import torch.nn as nn
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from torch.optim import AdamW
from train_mythos_adapter import MythosGPT2LoRA
import time

def run_coding_test():
    print("Loading Base GPT-2...")
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    base_model = GPT2LMHeadModel.from_pretrained("gpt2")
    
    print("Architecting Mythos with Depth-Wise LoRA...")
    mythos_model = MythosGPT2LoRA(base_model, prelude_len=4, coda_len=4, max_loops=3)
    
    # Freeze base, unfreeze Mythos
    for param in mythos_model.parameters():
        param.requires_grad = False
    mythos_model.recurrent.log_A.requires_grad = True
    mythos_model.recurrent.dt.requires_grad = True
    mythos_model.recurrent.B.requires_grad = True
    mythos_model.recurrent.loop_embedding.weight.requires_grad = True
    for param in mythos_model.recurrent.depth_lora.parameters():
        param.requires_grad = True
        
    print("\n--- Phase 1: Syntactic Loop Alignment ---")
    # Aligning the recurrent loop on unrelated Python code to calibrate to coding syntax
    python_alignment_text = """
def is_even(number):
    return number % 2 == 0

def greet(name):
    print(f"Hello, {name}!")
    
class Dog:
    def __init__(self, name):
        self.name = name
    def bark(self):
        print("Woof!")
"""
    
    inputs = tokenizer(python_alignment_text, return_tensors="pt").input_ids
    optimizer = AdamW(filter(lambda p: p.requires_grad, mythos_model.parameters()), lr=5e-3)
    
    mythos_model.train()
    epochs = 40
    print("Calibrating loops to Python Manifold...")
    for epoch in range(epochs):
        optimizer.zero_grad()
        loss, _ = mythos_model(inputs, labels=inputs)
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 10 == 0:
            print(f"Step {epoch+1}/{epochs} | Alignment Loss: {loss.item():.4f}")
            
    print("\n--- Phase 2: Unseen Coding Tests ---")
    mythos_model.eval()
    
    prompts = [
        "def multiply_two_numbers(a, b):\n    \"\"\"Returns the product of a and b\"\"\"\n   ",
        "def get_first_element(my_list):\n    \"\"\"Returns the first element of the list\"\"\"\n   ",
    ]
    
    for i, prompt in enumerate(prompts):
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids
        
        # Base generation
        base_out = base_model.generate(
            input_ids, max_length=40, do_sample=False, pad_token_id=tokenizer.eos_token_id
        )
        base_text = tokenizer.decode(base_out[0], skip_special_tokens=True)
        
        # Mythos Generation
        mythos_ids = input_ids.clone()
        with torch.no_grad():
            for _ in range(40 - mythos_ids.size(1)):
                logits = mythos_model(mythos_ids)
                next_token = torch.argmax(logits[:, -1, :], dim=-1).unsqueeze(-1)
                mythos_ids = torch.cat([mythos_ids, next_token], dim=-1)
                if next_token.item() == tokenizer.eos_token_id:
                    break
        mythos_text = tokenizer.decode(mythos_ids[0], skip_special_tokens=True)
        
        print(f"\n======================================")
        print(f"TEST {i+1}:")
        print(f"======================================")
        print(f"\n[STANDARD GPT-2]:\n{base_text}")
        print(f"\n--------------------------------------")
        print(f"\n[ALIGNED MYTHOS]:\n{mythos_text}")

if __name__ == "__main__":
    run_coding_test()
