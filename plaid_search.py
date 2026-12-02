import numpy as np
from neuro_compression import decompress
from colbert_search import maxsim

def search(q,docs,c,s,k=1000):
    # PLAID-inspired centroid pruning, not official PLAID implementation.
    sim=q@c.T
    approx=np.array([sim[:,ids].max(1).sum() for ids,p in docs])
    candidates=np.argsort(-approx)[:k]
    return sorted([(int(i),maxsim(q,decompress(*docs[i],c,s))) for i in candidates],key=lambda x:-x[1])
