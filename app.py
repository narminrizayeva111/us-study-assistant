"""Step 4 — Web demo. Run:  streamlit run app.py"""
import streamlit as st

from src import config
from src.rag import Retriever, answer

st.set_page_config(page_title="Study in the USA Assistant", page_icon="🎓")
st.title("🎓 Study in the USA Assistant")
st.caption("Answers questions about studying in the USA (scholarships, admissions, F-1 visa) "
           "for students from Azerbaijan — using official documents, with sources. "
           "Not legal advice: always confirm on the official website.")


@st.cache_resource(show_spinner="Building the document index (first start only)…")
def load_retriever():
    # data/processed/ is not in git, so on a fresh server (e.g. Streamlit Cloud) build it once.
    if not (config.INDEX_DIR / config.EMBEDDER / "vectors.npy").exists():
        from src import ingest
        from src.embed import build_index
        ingest.main()
        build_index(config.EMBEDDER)
    return Retriever(config.EMBEDDER)


retriever = load_retriever()

if "history" not in st.session_state:
    st.session_state.history = []

for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

question = st.chat_input("Ask in English, Russian or Azerbaijani…")
if question:
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching official documents…"):
            result = answer(question, retriever)
        st.markdown(result["answer"])
        with st.expander("Sources"):
            for i, p in enumerate(result["passages"], 1):
                link = p["url"] or p["source"]
                st.markdown(f"**[{i}] {p['title']}** — {link}  \n_score {p['score']:.2f}_\n\n> {p['text'][:400]}…")
    st.session_state.history.append({"role": "assistant", "content": result["answer"]})
