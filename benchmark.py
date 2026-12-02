import math

def metrics(ranking,relevant):
    relevant=set(relevant); top=ranking[:10]
    rr=next((1/i for i,d in enumerate(top,1) if d in relevant),0)
    dcg=sum(1/math.log2(i+1) for i,d in enumerate(top,1) if d in relevant)
    ideal=sum(1/math.log2(i+1) for i in range(1,min(10,len(relevant))+1))
    return {'MRR@10':rr,'NDCG@10':dcg/ideal if ideal else 0,'Recall@1000':len(set(ranking[:1000])&relevant)/len(relevant) if relevant else 0}
