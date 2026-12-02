import plotly.express as px

def draw(q,d,qt,dt): return px.imshow(q@d.T,x=dt,y=qt,color_continuous_scale='Viridis',aspect='auto',labels={'color':'O‘xshashlik'})
