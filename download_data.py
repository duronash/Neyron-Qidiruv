import json
import os
from pathlib import Path
from datasets import load_dataset

def download(n=None):
    n = int(os.environ.get("CORPUS_SIZE", "1000")) if n is None else n
    if not 1 <= n <= 10000: raise ValueError("CORPUS_SIZE: 1..10000")
    p=Path('data/corpus.json')
    if p.exists(): return json.loads(p.read_text(encoding='utf8'))
    ds=load_dataset('Tevatron/msmarco-passage-corpus', split='train', streaming=True)
    rows=[{'id':str(r['docid']), 'text':r['text']} for r in ds.take(n)]
    p.write_text(json.dumps(rows,ensure_ascii=False),encoding='utf8')
    return rows
