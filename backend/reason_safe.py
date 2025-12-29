import os

# Set environment variables
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

# Try to load AI model
model_loaded = False
tokenizer = None
model = None

try:
    from transformers import AutoTokenizer, AutoModelForCausalLM
    import torch
    
    MODEL_NAME = "microsoft/DialoGPT-medium"
    
    print("Loading AI model...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.float32,
        low_cpu_mem_usage=True
    )
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model_loaded = True
    print("AI model loaded successfully!")
    
except Exception as e:
    print(f"AI model failed: {e}")
    print("Using rule-based analysis")
    model_loaded = False

def reason(prompt: str) -> str:
    if model_loaded and model is not None:
        try:
            return ai_reasoning(prompt)
        except:
            return fallback_reasoning(prompt)
    else:
        return fallback_reasoning(prompt)

def ai_reasoning(prompt: str) -> str:
    analysis_prompt = f"Analyze ingredients: {prompt}. Health effects:"
    
    inputs = tokenizer(
        analysis_prompt,
        return_tensors="pt",
        truncation=True,
        max_length=300,
        padding=True
    )
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=80,
            temperature=0.8,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id
        )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    if "Health effects:" in response:
        response = response.split("Health effects:")[-1].strip()
    
    if len(response) < 10:
        return fallback_reasoning(prompt)
    
    return response

def fallback_reasoning(prompt: str) -> str:
    concerns = {
        'sugar': {'issues': ['blood sugar spikes', 'diabetes risk', 'tooth decay'], 'severity': 'moderate'},
        'salt': {'issues': ['high blood pressure', 'heart disease', 'kidney strain'], 'severity': 'moderate'}, 
        'wheat': {'issues': ['gluten sensitivity', 'celiac disease'], 'severity': 'low'},
        'flour': {'issues': ['refined carbs', 'low nutrients', 'blood sugar impact'], 'severity': 'low'},
        'milk': {'issues': ['lactose intolerance', 'dairy allergy'], 'benefits': ['calcium', 'protein'], 'severity': 'low'},
        'eggs': {'issues': ['cholesterol', 'egg allergy'], 'benefits': ['protein', 'vitamins'], 'severity': 'low'},
        'artificial': {'issues': ['chemical additives', 'allergic reactions', 'unknown long-term effects'], 'severity': 'high'},
        'corn syrup': {'issues': ['obesity risk', 'diabetes', 'metabolic syndrome'], 'severity': 'high'},
        'preservatives': {'issues': ['chemical exposure', 'sensitivities'], 'severity': 'moderate'},
        'oil': {'issues': ['high calories', 'trans fats'], 'benefits': ['essential fatty acids'], 'severity': 'low'},
        'sodium': {'issues': ['high blood pressure', 'water retention'], 'severity': 'moderate'}
    }
    
    text = prompt.lower()
    found = []
    
    # More sophisticated ingredient detection
    for ingredient, data in concerns.items():
        if ingredient in text or any(word in text for word in ingredient.split()):
            found.append((ingredient, data))
    
    if not found:
        # Check if there's any actual ingredient text
        if len(text.strip()) < 5:
            return "No ingredients detected. Please upload an image with visible ingredient text."
        else:
            return f"Analysis: Ingredients detected but no specific health concerns identified in our database. General recommendation: Check labels for allergens and follow dietary guidelines."
    
    analysis = "**Ingredient Health Analysis:**\n\n"
    
    for ingredient, data in found:
        analysis += f"**{ingredient.title()}:**\n"
        
        if 'issues' in data:
            # Show different number of issues for variety
            issue_count = min(len(data['issues']), 2 if len(found) > 2 else 3)
            for issue in data['issues'][:issue_count]:
                analysis += f"  - {issue}\n"
        
        if 'benefits' in data:
            for benefit in data['benefits']:
                analysis += f"  + {benefit}\n"
        
        analysis += f"  Risk level: {data['severity']}\n\n"
    
    # Dynamic recommendations based on what was found
    analysis += "**Personalized Recommendations:**\n"
    
    high_risk = [ing for ing, data in found if data['severity'] == 'high']
    moderate_risk = [ing for ing, data in found if data['severity'] == 'moderate']
    
    if high_risk:
        analysis += f"- Limit consumption of {', '.join(high_risk)} due to high health risks\n"
    if moderate_risk:
        analysis += f"- Monitor intake of {', '.join(moderate_risk)} - consume in moderation\n"
    
    analysis += "- Check for personal allergies and sensitivities\n"
    analysis += "- Consider healthier alternatives when possible\n"
    analysis += "- Consult healthcare professionals for personalized advice"
    
    return analysis