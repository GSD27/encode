from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import shutil
import uuid

from ocr import extract_text
from retrieve import load_docs, search
from memory import add_message, get_history
from reason import reason

app = FastAPI(title="Ingredient Co-Pilot API")

# ✅ CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ✅ LOAD CORPUS ON STARTUP
CORPUS_PATH = "data/ingredient_corpus.txt"
if os.path.exists(CORPUS_PATH):
    try:
        with open(CORPUS_PATH, "r", encoding="utf-8") as f:
            corpus = [line.strip() for line in f if line.strip()]
        load_docs(corpus)
        print(f"✅ Loaded {len(corpus)} items from corpus")
    except Exception as e:
        print(f"❌ Failed to load corpus: {e}")

@app.get("/")
async def root():
    return {"status": "online", "message": "Ingredient Co-Pilot API is running"}

@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    os.makedirs("temp", exist_ok=True)
    temp_path = f"temp/upload_{uuid.uuid4().hex}_{file.filename}"

    try:
        if not file.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="Please upload an image file")
        
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        text = extract_text(temp_path)
        
        if not text or "detected" in text.lower() or "error" in text.lower():
            return {
                "error": text if "Error" in text else "Could not extract ingredients. Please ensure the label is clear and well-lit.",
                "extracted_text": text
            }

        evidence = search(text)
        llm_prompt = f"Extracted Ingredients: {text}\n\nEvidence from Knowledge Base: {chr(10).join(evidence)}"
        
        # Get AI Analysis
        analysis = reason(llm_prompt)

        # 🚀 ACTIVE LEARNING: Write discovery back to Knowledge Base
        try:
            with open(CORPUS_PATH, "a", encoding="utf-8") as f:
                # Store the pairing so the AI 'remembers' next time
                clean_analysis = analysis[:150].replace('\n', ' ')
                f.write(f"\n{text[:60]}: {clean_analysis}")
            
            # Refresh Index
            with open(CORPUS_PATH, "r", encoding="utf-8") as f:
                load_docs([line.strip() for line in f if line.strip()])
            print(f"🧠 Learned new ingredient pattern: {text[:20]}...")
        except Exception as e:
            print(f"Learning Error: {e}")

        history_entry_user = f"Analyzed image with ingredients: {text[:100]}..."
        add_message("user", history_entry_user)
        add_message("assistant", analysis)

        return {
            "success": True,
            "analysis": analysis,
            "extracted_text": text,
            "evidence": evidence,
            "history": get_history()
        }

    except HTTPException as he:
        return {"error": he.detail}
    except Exception as e:
        print(f"Processing error: {e}")
        return {"error": f"An unexpected error occurred during processing: {str(e)}"}
    
    finally:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception as cleanup_error:
                print(f"Cleanup error: {cleanup_error}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
