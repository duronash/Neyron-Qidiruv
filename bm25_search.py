import re
from rank_bm25 import BM25Okapi

def tokens(s): return re.findall(r'\w+',s.lower())
def build(rows): return BM25Okapi([tokens(r['text']) for r in rows])
def search(model,q): return model.get_scores(tokens(q))
