---
title: NeuroSearch AI
sdk: docker
app_port: 7860
---

# NeuroSearch AI — tajriba prototipi
Windows / Python 3.11: ZIPni oching, VS Code terminalida `python hammasi.py` yozing. Birinchi ishga tushirishda internet, model yuklash va indekslash talab etiladi. 10 000 MS MARCO passage yuklanadi. CPUda indekslash uzoq davom etishi mumkin. Korpus o‘zgarsa indexes papkasidagi fayllarni o‘chiring. Faqat o‘zingiz yaratgan pickle indekslarini ishlating.

ColBERTv2 checkpointidan 128 o‘lchamli token vektorlari olinadi; bu rasmiy ColBERT tokenlash va PLAID serverining to‘liq nusxasi emas. 4-bit packed residual scalar quantization ishlatiladi, ko‘p bosqichli RVQ emas. PLAID-inspired centroid pruning va MaxSim, BM25, dense MiniLM va RRF mavjud. Benchmark uchun haqiqiy qrels JSON kerak; to‘liq MS MARCO dev sinovi kiritilmagan. GPU monitoring ajratilgan xotirani ko‘rsatadi, GPU utilization emas. Xolislik testi Jaccard bilan cheklangan. 8.8 mln indeks, maqsad metrikalari va latency tasdiqlanmagan. Model yuklash va end-to-end ishga tushirish bu muhitda tekshirilmagan. Python sintaksisi tekshirilgan.


## Cloud
Hugging Face Spaces: Docker SDK, Blank template. Upload repository files including Dockerfile and README.md. Default cloud corpus: 1000 passages; set CORPUS_SIZE=10000 before first startup for larger demo. Runtime files are not persistent on ephemeral storage. Initial indexing may take time. This is the original experimental retrieval implementation, not official PLAID or a validated full benchmark.
