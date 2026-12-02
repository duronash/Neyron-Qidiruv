from sentence_transformers import SentenceTransformer
import numpy as np
from pathlib import Path

def build(rows):
    model=SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2',cache_folder='models')
    p=Path('indexes/dense.npy')
    if not p.exists(): np.save(p,model.encode([r['text'] for r in rows],normalize_embeddings=True,show_progress_bar=True))
    return model,np.load(p)
def search(index,q):
    model,v=index
    return v@model.encode(q,normalize_embeddings=True)
