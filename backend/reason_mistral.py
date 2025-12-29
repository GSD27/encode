from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import os

# Alternative Mistral implementation with better error handling
def create_mistral_model():
    MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.2"
    
    try:
        # Try with fast tokenizer first
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    except Exception as e:
        print(f"Fast tokenizer failed: {e}")
        try:
            # Fallback to slow tokenizer with legacy mode
            tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False, legacy=True)
        except Exception as e2:
            print(f"Slow tokenizer failed: {e2}")
            # Final fallback - use a different model
            MODEL_NAME = "microsoft/DialoGPT-medium"
            tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if "mistral" in MODEL_NAME.lower() else None
    )
    
    return tokenizer, model

tokenizer, model = create_mistral_model()

def reason(prompt: str) -> str:
    inputs = tokenizer(prompt, return_tensors="pt")
    
    if hasattr(model, 'device'):
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=300,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id if tokenizer.eos_token_id else tokenizer.pad_token_id
        )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return response