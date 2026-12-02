import numpy as np
from sklearn.cluster import MiniBatchKMeans

def fit(vectors):
    x=np.concatenate(vectors)
    km=MiniBatchKMeans(n_clusters=min(128,len(x)),random_state=42,n_init=3).fit(x)
    c=km.cluster_centers_.astype('float32')
    residual=x-c[km.labels_]
    scale=np.maximum(np.max(np.abs(residual),axis=0)/7,1e-8)
    return c,scale

def compress(v,c,s):
    ids=((v[:,None,:]-c[None,:,:])**2).sum(2).argmin(1)
    a=np.clip(np.rint((v-c[ids])/s),-7,7).astype('int8')+7
    return ids.astype('uint16'),(a[:,::2]|(a[:,1::2]<<4)).astype('uint8')
def decompress(ids,p,c,s):
    a=np.empty((len(p),p.shape[1]*2),dtype='float32'); a[:,::2]=p&15; a[:,1::2]=p>>4
    return c[ids]+(a-7)*s
