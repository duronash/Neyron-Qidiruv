def fuse(*rankings,k=60):
    scores={}
    for ranking in rankings:
        for rank,i in enumerate(ranking,1): scores[int(i)]=scores.get(int(i),0)+1/(k+rank)
    return sorted(scores.items(),key=lambda x:-x[1])
