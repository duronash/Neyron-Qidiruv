import torch
import numpy as np
from transformers import AutoTokenizer, AutoModel
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

class ColBERT:
    def __init__(self):
        name='colbert-ir/colbertv2.0'
        self.device='cuda' if torch.cuda.is_available() else 'cpu'
        self.tokenizer=AutoTokenizer.from_pretrained(name,cache_dir='models')
        self.model=AutoModel.from_pretrained(name,cache_dir='models').to(self.device).eval()
        try:
            state=load_file(hf_hub_download(name,'model.safetensors',cache_dir='models'))
        except Exception:
            state=torch.load(hf_hub_download(name,'pytorch_model.bin',cache_dir='models'),map_location='cpu',weights_only=True)
        self.weight=state['linear.weight'].to(self.device)
    @torch.inference_mode()
    def encode(self,text,query=False):
        t=self.tokenizer(('[unused0] ' if query else '[unused1] ')+text,return_tensors='pt',truncation=True,max_length=32 if query else 180).to(self.device)
        h=self.model(**t).last_hidden_state
        v=torch.nn.functional.normalize(h@self.weight.T,dim=-1)[0]
        return v.cpu().numpy(),self.tokenizer.convert_ids_to_tokens(t['input_ids'][0].tolist())
def maxsim(q,d): return float((q@d.T).max(axis=1).sum())
