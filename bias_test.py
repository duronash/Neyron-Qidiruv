def compare(a,b,k=10):
    a,b=set(a[:k]),set(b[:k]); return len(a&b)/len(a|b) if a|b else 1.0
