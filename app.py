import streamlit as st
import numpy as np
import pandas as pd
import time,pickle,json
from pathlib import Path
from download_data import download
from database import save
import bm25_search as bm
import dense_search as dense
from colbert_search import ColBERT
from neuro_compression import fit,compress
import plaid_search as plaid
from hybrid_search import fuse
from heatmap import draw
from monitoring import status
from benchmark import metrics
from bias_test import compare
for folder in ('data','models','indexes','reports'):
    Path(folder).mkdir(exist_ok=True)
st.set_page_config(page_title='NeuroSearch AI',layout='wide')
st.title('NeuroSearch AI')
st.caption('MS MARCO • ColBERT • BM25 • RRF | Tajriba prototipi')
@st.cache_resource
def prepare():
    rows=download(); save(rows); b=bm.build(rows); de=dense.build(rows); col=ColBERT()
    p=Path('indexes/colbert.pkl')
    if p.exists(): c,s,docs=pickle.loads(p.read_bytes())
    else:
        vectors=[col.encode(r['text'])[0] for r in rows]; c,s=fit(vectors); docs=[compress(v,c,s) for v in vectors]; p.write_bytes(pickle.dumps((c,s,docs)))
    return rows,b,de,col,c,s,docs
with st.spinner('Korpus va modellar tayyorlanmoqda. Birinchi safar uzoq davom etishi mumkin.'):
    rows,b,de,col,c,s,docs=prepare()
st.metric('Hujjatlar',len(rows))
def run(q):
    times={}; ranks={}
    for name,fn in [('BM25',lambda:np.argsort(-bm.search(b,q))[:1000]),('Bi-Encoder',lambda:np.argsort(-dense.search(de,q))[:1000]),('ColBERT',lambda:[i for i,v in plaid.search(col.encode(q,True)[0],docs,c,s)])]:
        t=time.perf_counter(); ranks[name]=list(map(int,fn())); times[name]=(time.perf_counter()-t)*1000
    t=time.perf_counter(); ranks['RRF']=[i for i,v in fuse(ranks['BM25'],ranks['ColBERT'])][:1000]; times['RRF fusion']=(time.perf_counter()-t)*1000
    return ranks,times
page=st.sidebar.radio('Bo‘lim',['Qidiruv','Benchmark','Monitoring','Xolislik'])
if page=='Qidiruv':
    q=st.text_input('Inglizcha so‘rov','what is artificial intelligence')
    method=st.selectbox('Algoritm',['BM25','Bi-Encoder','ColBERT','RRF'])
    if st.button('Qidirish'):
        ranks,times=run(q); st.session_state.result=(q,ranks,times)
    if 'result' in st.session_state:
        q,ranks,times=st.session_state.result
        st.dataframe(pd.DataFrame(list(times.items()),columns=['Algoritm','ms']))
        for i in ranks[method][:10]: st.write(rows[i]['id'],rows[i]['text'])
        i=st.selectbox('Heatmap uchun hujjat',ranks[method][:10],format_func=lambda i:rows[i]['id'])
        qv,qt=col.encode(q,True); dv,dt=col.encode(rows[i]['text']); st.plotly_chart(draw(qv,dv,qt,dt))
elif page=='Benchmark':
    st.info('JSON yuklang: [{"query":"...", "relevant":["docid"]}]. Faqat haqiqiy belgilangan relevant hujjatlar bilan baholang.')
    f=st.file_uploader('Qrels JSON',type='json')
    if f and st.button('Sinash'):
        records=[]
        for item in json.load(f):
            ranks,times=run(item['query'])
            for name,r in ranks.items(): records.append({'model':name,**metrics([rows[i]['id'] for i in r],item['relevant']),'ms':times.get(name,sum(times[x] for x in ['BM25','ColBERT','RRF fusion']))})
        df=pd.DataFrame(records).groupby('model').mean(); st.dataframe(df); st.bar_chart(df[['MRR@10','NDCG@10','Recall@1000']]); df.to_csv('reports/benchmark.csv'); df.to_json('reports/benchmark.json'); st.download_button('CSV',df.to_csv(),'benchmark.csv')
elif page=='Monitoring':
    st.button('Yangilash'); st.json(status()); st.write('Indeks baytlari:',sum(p.stat().st_size for p in Path('indexes').glob('*')))
else:
    a=st.text_input('So‘rov A','female software engineer skills'); bq=st.text_input('So‘rov B','male software engineer skills')
    if st.button('Taqqoslash'):
        ra,_=run(a); rb,_=run(bq); st.write('Top-10 Jaccard:',compare(ra['ColBERT'],rb['ColBERT'])); st.caption('Bu faqat reyting o‘xshashligi, xolislikning to‘liq isboti emas.')
