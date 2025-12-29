import os
import re
import json

# Set environment variables for performance and stability
os.environ["TOKENIZERS_PARALLELISM"] = "false"
# Move model cache to D: drive project folder because C: is full
os.environ["HF_HOME"] = os.path.join(os.getcwd(), "models_cache")

# Preferred models in order - Upgraded to 'base' for deeper reasoning
MODELS = [
    ("google/flan-t5-base", "seq2seq"),  # 250M params: significantly better at 'Why' and 'Role'
    ("microsoft/DialoGPT-medium", "causal")
]

_tokenizer = None
_model = None
_model_name = None
_model_type = None

def load_ai_model():
    """Lazily load the best available AI model"""
    global _tokenizer, _model, _model_name, _model_type
    
    if _model is not None:
        return True

    # Delayed imports to avoid WinError 1114 at startup
    from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSeq2SeqLM
    import torch
    
    for model_name, m_type in MODELS:
        try:
            print(f"Attempting to load {model_name}...")
            _tokenizer = AutoTokenizer.from_pretrained(model_name)
            
            # Use CPU to avoid GPU DLL issues
            device = "cpu"
            dtype = torch.float32
            
            if m_type == "seq2seq":
                _model = AutoModelForSeq2SeqLM.from_pretrained(
                    model_name,
                    torch_dtype=dtype
                ).to(device)
            else:
                _model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    torch_dtype=dtype
                ).to(device)
            
            if _tokenizer.pad_token is None:
                _tokenizer.pad_token = _tokenizer.eos_token
            
            _model_name = model_name
            _model_type = m_type
            print(f"✅ Successfully loaded {model_name} on {device}")
            return True
        except Exception as e:
            print(f"⚠️ Failed to load {model_name}: {e}")
            import traceback
            traceback.print_exc() # Show full error
            continue
    
    return False

def call_model(prompt, max_tokens=100):
    """Generic helper to call the loaded model"""
    if not load_ai_model():
        return None
    
    import torch
    inputs = _tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(_model.device)
    
    with torch.no_grad():
        outputs = _model.generate(
            **inputs, 
            max_new_tokens=max_tokens,
            temperature=0.5, # Lower temperature for consistency
            do_sample=True,
            pad_token_id=_tokenizer.pad_token_id
        )
    
    response = _tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Clean up DialoGPT responses which often echo the prompt
    if _model_name and "DialoGPT" in _model_name:
        if prompt in response:
            response = response.replace(prompt, "").strip()
    
    return response

def refine_ingredients(raw_text: str) -> list:
    """HEAVY WORK: Use AI to clean text and validate if it's actually food"""
    if not raw_text or len(raw_text) < 5:
        return []

    # First, a sanity check: is this even food-related?
    prompt = f"Identify if the following text contains food ingredients. If yes, list them clearly. If no, say 'INVALID'. Text: {raw_text}"
    response = call_model(prompt, max_tokens=50)
    
    # Check if AI responded correctly
    if response and "INVALID" in response.upper():
        return []

    if response:
        # Clean the list from AI response
        ingredients = [i.strip() for i in re.split(r'[,.\n]', response) if len(i.strip()) > 2]
        if ingredients:
            return ingredients

    # Fallback to basic regex cleaning if AI is unavailable or fails
    cleaned = raw_text.replace('\n', ', ').strip()
    return [i.strip() for i in re.split(r'[,|;]', cleaned) if len(i.strip()) > 3]

def reason(prompt: str) -> str:
    """AI Co-pilot: Dynamic Reasoning via RAG + Neural Memory"""
    
    # 1. Parse the Incoming Intent (Ingredients + RAG Evidence)
    parts = prompt.split("Evidence from Knowledge Base:")
    raw_ocr_part = parts[0].replace("Extracted Ingredients:", "").strip()
    evidence_part = parts[1].strip() if len(parts) > 1 else "No direct database matches."
    
    ingredients_list = refine_ingredients(raw_ocr_part)
    
    if not ingredients_list:
        return "### 🔍 No Ingredients Found\n\nI couldn't identify any ingredients in that scan. Please try a clearer, more focused photo of the 'Ingredients' section."

    ingredients_str = ", ".join(ingredients_list)
    from memory import get_history
    prev_context = str(get_history()[-2:]) # Look at last 2 interactions for context

    # 2. The Logic Step (Dynamic Synthesis)
    if load_ai_model():
        try:
            analysis_prompt = (
                f"You are a Health Co-pilot. Previous context: {prev_context}\n\n"
                f"NOW ANALYZING: {ingredients_str}\n"
                f"EXPERT EVIDENCE: {evidence_part}\n\n"
                "YOUR TASK:\n"
                "1. FOR EVERY UNIQUE INGREDIENT: Explain WHY it's used (texture, shelf-life, flavor) vs its HEALTH IMPACT.\n"
                "2. INTENT-FIRST VERDICT: Why should the user choose or avoid this?\n"
                "3. HONESTY: If an ingredient is controversial or evidence is mixed, say so.\n"
                "4. NO GENERIC ANSWERS: Do not use template phrases. Be a reasoning partner.\n\n"
                "Co-pilot Assessment:"
            )
            
            ai_output = call_model(analysis_prompt, max_tokens=450)
            
            if ai_output and len(ai_output) > 60:
                return (
                    f"### I've decoded this for you.\n\n"
                    f"{ai_output}\n\n"
                    f"--- \n"
                    f"*Targeted Ingredients: {ingredients_str}*"
                )
        except Exception as e:
            print(f"Deep Reasoning Fail: {e}")
    
    return fallback_co_pilot(ingredients_list, evidence_part)

def fallback_co_pilot(ingredients: list, evidence: str) -> str:
    """Dynamic Fallback: Even without the LLM, we reason using the RAG evidence"""
    main_item = ingredients[0].title() if ingredients else "This product"
    
    return (
        f"### 🛡️ Smart Assessment (Offline Mode)\n\n"
        f"I've analyzed **{main_item}** and found these key things:\n\n"
        f"**1. High Impact Markers:** {evidence}\n\n"
        f"**2. Why it matters:** Most manufacturers use these to keep the price low and the shelf-life long. "
        f"Specifically, {', '.join(ingredients[:3])} are used for consistency, but can lead to energy crashes.\n\n"
        f"**3. My Verdict:** This is a processed choice. If you're looking for stability, search for a whole-food version with fewer than 5 ingredients."
    )
