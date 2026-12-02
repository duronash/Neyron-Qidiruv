
import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import time
import pickle
import json
from pathlib import Path

from download_data import download
from database import save
import bm25_search as bm
import dense_search as dense
from colbert_search import ColBERT
from neuro_compression import fit, compress
import plaid_search as plaid
from hybrid_search import fuse
from heatmap import draw
from monitoring import status
from benchmark import metrics
from bias_test import compare


st.set_page_config(
    page_title="NeuroSearch AI",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.stApp {
    background-color: #f1f5f9;
    color: #172554;
}
[data-testid="stSidebar"] {
    background-color: #102344;
}
[data-testid="stSidebar"] * {
    color: #ffffff !important;
}
[data-testid="stMetric"] {
    background: white;
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #dbeafe;
    box-shadow: 0 4px 12px #00000008;
}
[data-testid="stMetricValue"] {
    color: #2563eb;
}
.stButton > button {
    background: #2563eb;
    color: white;
    border: none;
    border-radius: 10px;
    padding: 10px 25px;
    font-weight: 600;
}
.stButton > button:hover {
    background: #1d4ed8;
    color: white;
}
.stTextInput input {
    background-color: white;
    color: #172554;
}
.hero {
    background: linear-gradient(120deg, #102344, #2563eb);
    padding: 30px;
    border-radius: 18px;
    color: white;
    margin-bottom: 25px;
}
.hero h1 {
    color: white;
    margin: 0;
    font-size: 38px;
}
.hero p {
    color: #dbeafe;
    margin-top: 8px;
}
</style>
""", unsafe_allow_html=True)


for folder in ("data", "models", "indexes", "reports"):
    Path(folder).mkdir(exist_ok=True)


st.markdown("""
<div class="hero">
    <h1>🔎 NeuroSearch AI</h1>
    <p>Neyron tarmoqlarga asoslangan intellektual qidiruv tizimi</p>
    <p>MS MARCO · BM25 · Bi-Encoder · ColBERT · RRF</p>
</div>
""", unsafe_allow_html=True)


@st.cache_resource
def prepare():
    rows = download()
    save(rows)

    b = bm.build(rows)
    de = dense.build(rows)
    col = ColBERT()

    p = Path("indexes/colbert.pkl")

    if p.exists():
        c, s, docs = pickle.loads(p.read_bytes())
    else:
        vectors = [
            col.encode(r["text"])[0]
            for r in rows
        ]

        c, s = fit(vectors)

        docs = [
            compress(v, c, s)
            for v in vectors
        ]

        p.write_bytes(pickle.dumps((c, s, docs)))

    return rows, b, de, col, c, s, docs


with st.spinner("Korpus va neyron modellar tayyorlanmoqda..."):
    rows, b, de, col, c, s, docs = prepare()


m1, m2, m3 = st.columns(3)

m1.metric("📚 Hujjatlar", len(rows))
m2.metric("⚙️ Algoritmlar", 4)
m3.metric("🟢 Tizim holati", "Faol")


def run(q):
    times = {}
    ranks = {}

    algorithms = [
        (
            "BM25",
            lambda: np.argsort(-bm.search(b, q))[:1000]
        ),
        (
            "Bi-Encoder",
            lambda: np.argsort(-dense.search(de, q))[:1000]
        ),
        (
            "ColBERT",
            lambda: [
                i for i, v in plaid.search(
                    col.encode(q, True)[0],
                    docs, c, s
                )
            ]
        )
    ]

    for name, fn in algorithms:
        t = time.perf_counter()

        ranks[name] = list(map(int, fn()))

        times[name] = (
            time.perf_counter() - t
        ) * 1000

    t = time.perf_counter()

    ranks["RRF"] = [
        i for i, v in fuse(
            ranks["BM25"],
            ranks["ColBERT"]
        )
    ][:1000]

    times["RRF fusion"] = (
        time.perf_counter() - t
    ) * 1000

    return ranks, times


st.sidebar.title("NeuroSearch AI")
st.sidebar.caption("Boshqaruv paneli")

page = st.sidebar.radio(
    "Bo‘limni tanlang",
    ["Qidiruv", "Benchmark", "Monitoring", "Xolislik"]
)

st.sidebar.divider()
st.sidebar.write("Neyron qidiruv tizimi")
st.sidebar.caption("Tajriba prototipi · 2026")


# =========================
# QIDIRUV
# =========================

if page == "Qidiruv":

    st.header("🔎 Intellektual qidiruv")

    q = st.text_input(
        "Inglizcha so‘rov",
        "what is artificial intelligence"
    )

    method = st.selectbox(
        "Qidiruv algoritmi",
        ["BM25", "Bi-Encoder", "ColBERT", "RRF"]
    )

    if st.button("🔍 Qidirish", use_container_width=True):

        if not q.strip():
            st.warning("Qidiruv so‘rovini kiriting!")
        else:
            with st.spinner("Hujjatlar qidirilmoqda..."):
                ranks, times = run(q.strip())

                st.session_state.result = (
                    q.strip(), ranks, times
                )

    if "result" in st.session_state:

        searched_q, ranks, times = st.session_state.result

        st.success(
            f"Bajarilgan so‘rov: {searched_q}"
        )

        st.subheader("⚡ Algoritmlar tezligi")

        speed_df = pd.DataFrame(
            list(times.items()),
            columns=["Algoritm", "ms"]
        )

        fig = px.bar(
            speed_df,
            x="Algoritm",
            y="ms",
            color="Algoritm",
            text_auto=".2f",
            template="plotly_white"
        )

        fig.update_layout(
            showlegend=False,
            height=350,
            yaxis_title="Vaqt (ms)"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.caption(
            "RRF fusion faqat natijalarni "
            "birlashtirish vaqtini bildiradi."
        )

        st.dataframe(
            speed_df,
            use_container_width=True,
            hide_index=True
        )

        st.subheader("📄 Qidiruv natijalari")

        top = ranks[method][:10]

        for position, i in enumerate(top, 1):

            with st.container(border=True):

                st.markdown(
                    f"**{position}. Hujjat ID: "
                    f"{rows[i]['id']}**"
                )

                st.write(rows[i]["text"])

        if top:

            st.subheader("🎨 Interaktiv Heatmap")

            i = st.selectbox(
                "Heatmap uchun hujjat",
                top,
                format_func=lambda i: rows[i]["id"]
            )

            qv, qt = col.encode(searched_q, True)
            dv, dt = col.encode(rows[i]["text"])

            st.plotly_chart(
                draw(qv, dv, qt, dt),
                use_container_width=True
            )


# =========================
# BENCHMARK
# =========================

elif page == "Benchmark":

    st.header("📊 Algoritmlarni baholash")

    st.info(
        "Qrels JSON faylini yuklang. "
        "Faqat haqiqatan mos hujjatlar "
        "asosida baholang."
    )

    st.code(
        '[{"query":"health and life insurance",'
        '"relevant":["787"]}]',
        language="json"
    )

    f = st.file_uploader(
        "Qrels JSON",
        type="json"
    )

    if f and st.button("📊 Sinash"):

        try:
            items = json.loads(f.getvalue())

            if not isinstance(items, list) or not items:
                raise ValueError(
                    "JSON bo‘sh bo‘lmagan ro‘yxat bo‘lishi kerak."
                )

            for item in items:
                if (
                    not isinstance(item, dict)
                    or not isinstance(item.get("query"), str)
                    or not item["query"].strip()
                    or not isinstance(item.get("relevant"), list)
                    or not item["relevant"]
                ):
                    raise ValueError(
                        "query va relevant maydonlarini tekshiring."
                    )

            records = []

            progress = st.progress(0)

            for n, item in enumerate(items):

                ranks, times = run(item["query"])

                for name, r in ranks.items():

                    elapsed = times.get(
                        name,
                        sum(
                            times[x]
                            for x in [
                                "BM25",
                                "ColBERT",
                                "RRF fusion"
                            ]
                        )
                    )

                    records.append({
                        "model": name,
                        **metrics(
                            [rows[i]["id"] for i in r],
                            item["relevant"]
                        ),
                        "ms": elapsed
                    })

                progress.progress(
                    (n + 1) / len(items)
                )

            df = (
                pd.DataFrame(records)
                .groupby("model")
                .mean()
            )

            st.session_state.benchmark_df = df

            df.to_csv("reports/benchmark.csv")
            df.to_json("reports/benchmark.json")

        except (ValueError, TypeError, KeyError) as e:
            st.error(f"JSON yoki ma’lumot xatosi: {e}")

    if "benchmark_df" in st.session_state:

        df = st.session_state.benchmark_df

        st.subheader("Baholash natijalari")

        st.dataframe(
            df.round(4),
            use_container_width=True
        )

        chart_df = df.reset_index().melt(
            id_vars="model",
            value_vars=[
                "MRR@10",
                "NDCG@10",
                "Recall@1000"
            ],
            var_name="Metrika",
            value_name="Qiymat"
        )

        fig = px.bar(
            chart_df,
            x="model",
            y="Qiymat",
            color="Metrika",
            barmode="group",
            text_auto=".2f",
            template="plotly_white"
        )

        fig.update_layout(
            yaxis_range=[0, 1.1],
            xaxis_title="Algoritmlar",
            height=450
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.download_button(
            "📥 CSV hisobotni yuklash",
            df.to_csv(),
            "benchmark.csv",
            mime="text/csv"
        )

        st.download_button(
            "📥 JSON hisobotni yuklash",
            df.to_json(),
            "benchmark.json",
            mime="application/json"
        )


# =========================
# MONITORING
# =========================

elif page == "Monitoring":

    st.header("🖥️ Tizim monitoringi")

    st.button("🔄 Yangilash")

    info = status()

    cpu = float(info.get("CPU %", 0))
    ram = float(info.get("RAM %", 0))
    gpu = info.get("GPU", "Mavjud emas")
    gpu_mb = info.get("GPU ajratilgan MB", 0)

    size = sum(
        p.stat().st_size
        for p in Path("indexes").glob("*")
        if p.is_file()
    )

    c1, c2 = st.columns(2)

    with c1:
        st.metric("CPU yuklanishi", f"{cpu:.1f}%")
        st.progress(max(0.0, min(cpu / 100, 1.0)))

    with c2:
        st.metric("RAM bandligi", f"{ram:.1f}%")
        st.progress(max(0.0, min(ram / 100, 1.0)))

    c3, c4 = st.columns(2)

    c3.metric("GPU", str(gpu))
    c4.metric("GPU xotirasi", f"{gpu_mb} MB")

    st.metric(
        "📦 Indeks hajmi",
        f"{size / 1_000_000:.2f} MB"
    )

    resource_df = pd.DataFrame({
        "Resurs": ["CPU", "RAM"],
        "Foiz": [cpu, ram]
    })

    fig = px.bar(
        resource_df,
        x="Resurs",
        y="Foiz",
        color="Resurs",
        text_auto=".1f",
        template="plotly_white"
    )

    fig.update_layout(
        yaxis_range=[0, 100],
        showlegend=False,
        height=350
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "Ko‘rsatkichlar server muhitiga tegishli. "
        "Yangilash tugmasi orqali qayta o‘lchanadi."
    )

    with st.expander("Texnik ma’lumotlar"):
        st.json(info)


# =========================
# XOLISLIK
# =========================

else:

    st.header("⚖️ Qidiruv natijalari xolisligi")

    st.info(
        "Ikki so‘rov bo‘yicha topilgan "
        "hujjatlar o‘xshashligini taqqoslash."
    )

    a = st.text_input(
        "So‘rov A",
        "female software engineer skills"
    )

    bq = st.text_input(
        "So‘rov B",
        "male software engineer skills"
    )

    if st.button("⚖️ Taqqoslash"):

        if not a.strip() or not bq.strip():
            st.warning("Ikkala so‘rovni ham kiriting!")

        else:

            with st.spinner("Natijalar taqqoslanmoqda..."):

                ra, _ = run(a)
                rb, _ = run(bq)

                score = compare(
                    ra["ColBERT"],
                    rb["ColBERT"]
                )

                st.metric(
                    "Top-10 Jaccard",
                    f"{score * 100:.2f}%"
                )

                st.progress(
                    max(0.0, min(float(score), 1.0))
                )

                sa = set(ra["ColBERT"][:10])
                sb = set(rb["ColBERT"][:10])

                common = len(sa & sb)
                only_a = len(sa - sb)
                only_b = len(sb - sa)

                x1, x2, x3 = st.columns(3)

                x1.metric("Umumiy", common)
                x2.metric("Faqat A", only_a)
                x3.metric("Faqat B", only_b)

                fig = px.pie(
                    names=[
                        "Umumiy",
                        "Faqat A",
                        "Faqat B"
                    ],
                    values=[
                        common,
                        only_a,
                        only_b
                    ],
                    hole=0.55,
                    template="plotly_white",
                    color_discrete_sequence=[
                        "#2563eb",
                        "#38bdf8",
                        "#94a3b8"
                    ]
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                st.caption(
                    "Jaccard hujjatlar to‘plamining "
                    "o‘xshashligini bildiradi. "
                    "Bu tizimning to‘liq xolisligini "
                    "isbotlamaydi."
                )


st.divider()

st.caption(
    "NeuroSearch AI | Intellektual qidiruv tizimi | 2026"
)
