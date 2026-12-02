import os,sys,subprocess,importlib.util
from pathlib import Path
os.environ.setdefault("CORPUS_SIZE", "10000")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))
os.chdir(Path(__file__).resolve().parent)
for p in ['data','models','indexes','reports']: Path(p).mkdir(exist_ok=True)
if any(importlib.util.find_spec(m) is None for m in ['streamlit','torch','datasets','rank_bm25','sentence_transformers','sklearn','plotly','psutil']):
    subprocess.check_call([sys.executable,'-m','pip','install','-r','requirements.txt'])
subprocess.check_call([sys.executable,'-m','streamlit','run','app.py'])
