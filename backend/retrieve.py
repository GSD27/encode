import numpy as np

docs = []

def load_docs(texts):
    global docs
    if not texts:
        return
    docs = [t.strip() for t in texts if t.strip()]
    print(f"✅ Loaded {len(docs)} items (Keywords Index)")

def search(query, k=3):
    global docs
    
    if not docs:
        return ["No knowledge base available"]
    
    try:
        # Simple but effective keyword matching
        query_words = set(query.lower().split())
        
        # Score each doc based on keyword overlap
        matches = []
        for doc in docs:
            doc_words = set(doc.lower().split())
            score = len(query_words.intersection(doc_words))
            if score > 0:
                matches.append((score, doc))
        
        # Sort by score descending
        matches.sort(key=lambda x: x[0], reverse=True)
        
        results = [m[1] for m in matches[:k]]
        return results if results else ["No specific evidence found"]
        
    except Exception as e:
        print(f"Search error: {e}")
        return ["Search fallback triggered"]
