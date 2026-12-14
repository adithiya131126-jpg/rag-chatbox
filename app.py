"""Advanced context-free RAG chatbox (single file)."""
import os, json, logging, hashlib, time
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

import numpy as np
import streamlit as st
import faiss
from sentence_transformers import SentenceTransformer, CrossEncoder
from pypdf import PdfReader
from docx import Document as DocxDocument
import openai

# Load .env if present
_env_path = Path(__file__).parent / ".env"
if _env_path.exists():
    for line in _env_path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("rag-chatbox")

# ---------------- Config ----------------
EMBED_MODEL_DEFAULT = "all-MiniLM-L6-v2"
RERANK_MODEL_DEFAULT = "cross-encoder/ms-marco-MiniLM-L-6-v2"
LLM_MODEL_DEFAULT = "gpt-4o-mini"

st.set_page_config(page_title="Advanced RAG Chatbox", page_icon="💬", layout="wide")

# ---------------- Session state ----------------
def init_state():
    defaults = {
        "theme": "dark",
        "messages": [],
        "chunks": [],
        "metas": [],
        "faiss_index": None,
        "bm25": None,
        "embedder": None,
        "reranker": None,
        "top_k": 5,
        "threshold": 0.3,
        "chunk_size": 500,
        "chunk_overlap": 80,
        "hybrid": True,
        "rerank": False,
        "multi_turn": True,
        "conversation_history_enabled": False,
        "response_mode": "Auto",
        "history": [],
        "api_key": os.getenv("OPENAI_API_KEY", ""),
        "llm_provider": "ollama",
        "ollama_url": "http://localhost:11434",
        "ollama_model": "qwen3.5:4b",
        "gemini_key": os.getenv("GEMINI_API_KEY", ""),
        "gemini_model": "gemini-1.5-flash",
        "llm_model": LLM_MODEL_DEFAULT,
        "embed_model": EMBED_MODEL_DEFAULT,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v
    # sync api key from env if empty
    if not st.session_state.get("api_key"):
        st.session_state.api_key = os.getenv("OPENAI_API_KEY", "")

init_state()

# ---------------- Theme CSS ----------------
def inject_css(theme):
    if theme == "dark":
        bg, fg, card, accent = "#0f1117", "#e6e6e6", "#1a1d27", "#7c6af7"
    else:
        bg, fg, card, accent = "#ffffff", "#1a1a1a", "#f4f4f6", "#5b4bdb"
    st.markdown(f"""
    <style>
    .stApp {{ background:{bg}; color:{fg}; }}
    .chat-bubble-user {{ background:{accent}; color:white; padding:10px 14px; border-radius:16px 16px 4px 16px; margin:6px 0; max-width:80%; float:right; clear:both; }}
    .chat-bubble-ai {{ background:{card}; color:{fg}; padding:10px 14px; border-radius:16px 16px 16px 4px; margin:6px 0; max-width:80%; float:left; clear:both; border:1px solid #333; }}
    .source-card {{ background:{card}; border:1px solid #444; border-radius:8px; padding:8px; margin:4px 0; font-size:12px; }}
    .meta {{ font-size:11px; opacity:0.7; }}
    </style>
    """, unsafe_allow_html=True)

inject_css(st.session_state.theme)

def classify_query(q):
    ql = q.lower().strip()
    greetings = {"hi", "hello", "hey", "how are you", "who are you", "what can you do", "help"}
    if ql in greetings or ql.startswith(("hi ", "hello ", "hey ")):
        return "general"
    rag_signals = ["document", "uploaded", "pdf", "knowledge base", "policy", "summarize", "what does my", "in my file", "source"]
    if any(s in ql for s in rag_signals):
        return "rag"
    # general knowledge / coding questions
    general_signals = ["explain", "write", "code", "python", "program", "what is", "how to", "machine learning"]
    if any(s in ql for s in general_signals) and "document" not in ql and "uploaded" not in ql:
        return "general"
    # default: if knowledge base has chunks, try rag; else general
    if st.session_state.chunks:
        return "rag"
    return "general"
    text = text.strip()
    if not text:
        return []
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + size, n)
        chunks.append(text[start:end])
        if end == n:
            break
        start = end - overlap
        if start < 0:
            start = 0
    return chunks

def load_document(file) -> str:
    name = file.name.lower()
    if name.endswith(".pdf"):
        reader = PdfReader(file)
        return "\n".join(p.extract_text() or "" for p in reader.pages)
    if name.endswith(".docx"):
        doc = DocxDocument(file)
        return "\n".join(p.text for p in doc.paragraphs)
    if name.endswith(".txt") or name.endswith(".md"):
        return file.read().decode("utf-8", errors="ignore")
    return ""

def get_embedder():
    if st.session_state.embedder is None:
        st.session_state.embedder = SentenceTransformer(st.session_state.embed_model)
    return st.session_state.embedder

def get_reranker():
    if st.session_state.reranker is None:
        st.session_state.reranker = CrossEncoder(st.session_state.rerank_model if "rerank_model" in st.session_state else RERANK_MODEL_DEFAULT)
    return st.session_state.reranker

def build_index(chunks, metas):
    if not chunks:
        st.session_state.faiss_index = None
        st.session_state.bm25 = None
        return
    emb = get_embedder()
    vecs = emb.encode(chunks, convert_to_numpy=True, normalize_embeddings=True)
    idx = faiss.IndexFlatIP(vecs.shape[1])
    idx.add(vecs.astype("float32"))
    st.session_state.faiss_index = idx
    # BM25 simple
    # Simple BM25 implementation (no external dependency)
    class SimpleBM25:
        def __init__(self, corpus):
            self.corpus = [c.lower().split() for c in corpus]
            self.N = len(self.corpus)
            self.avgdl = sum(len(d) for d in self.corpus) / max(self.N, 1)
            self.df = {}
            for d in self.corpus:
                for t in set(d):
                    self.df[t] = self.df.get(t, 0) + 1
            self.k1 = 1.5
            self.b = 0.75
        def get_scores(self, query_tokens):
            scores = [0.0] * self.N
            for q in query_tokens:
                if q not in self.df:
                    continue
                idf = np.log((self.N - self.df[q] + 0.5) / (self.df[q] + 0.5) + 1)
                for i, d in enumerate(self.corpus):
                    tf = d.count(q)
                    denom = tf + self.k1 * (1 - self.b + self.b * len(d) / self.avgdl)
                    scores[i] += idf * (tf * (self.k1 + 1)) / (denom + 1e-9)
            return scores
    st.session_state.bm25 = SimpleBM25(chunks)
    st.session_state.chunks = chunks
    st.session_state.metas = metas
    log.info("Indexed %d chunks", len(chunks))

def retrieve(query, top_k, threshold, hybrid):
    chunks = st.session_state.chunks
    if not chunks or st.session_state.faiss_index is None:
        return []
    emb = get_embedder()
    qv = emb.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
    scores, ids = st.session_state.faiss_index.search(qv, min(top_k * 2, len(chunks)))
    vec_results = [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]
    # keyword
    kw_scores = {}
    if hybrid and st.session_state.bm25 is not None:
        toks = query.lower().split()
        raw = st.session_state.bm25.get_scores(toks)
        for i, s in enumerate(raw):
            kw_scores[i] = float(s)
    # fuse
    fused = {}
    for i, s in vec_results:
        fused[i] = s
    if kw_scores:
        mx = max(kw_scores.values()) if kw_scores else 1
        for i, s in kw_scores.items():
            norm = s / mx if mx > 0 else 0
            fused[i] = fused.get(i, 0) + 0.3 * norm
    # filter threshold
    out = []
    for i, s in fused.items():
        if s >= threshold:
            out.append((i, s))
    out.sort(key=lambda x: x[1], reverse=True)
    out = out[:top_k]
    if st.session_state.rerank and out:
        try:
            rr = get_reranker()
            pairs = [(query, chunks[i]) for i, _ in out]
            rs = rr.predict(pairs)
            out = sorted([(out[j][0], float(rs[j])) for j in range(len(out))], key=lambda x: x[1], reverse=True)
        except Exception as e:
            log.warning("rerank failed: %s", e)
    return [(st.session_state.chunks[i], st.session_state.metas[i], s) for i, s in out]

def llm_chat(system, user, history=None):
    provider = st.session_state.llm_provider
    msgs = [{"role": "system", "content": system}]
    if history:
        msgs.extend(history)
    msgs.append({"role": "user", "content": user})
    if provider == "openai":
        import openai as _o
        client = _o.OpenAI(api_key=st.session_state.api_key)
        resp = client.chat.completions.create(model=st.session_state.llm_model, messages=msgs, stream=False)
        return resp.choices[0].message.content
    if provider == "ollama":
        import requests
        url = st.session_state.ollama_url.rstrip("/") + "/api/chat"
        payload = {"model": st.session_state.ollama_model, "messages": msgs, "stream": False}
        r = requests.post(url, json=payload, timeout=300)
        if r.status_code != 200:
            raise RuntimeError(f"Ollama error {r.status_code}: {r.text}")
        data = r.json()
        return data.get("message", {}).get("content", "") or data.get("response", "")
    if provider == "gemini":
        import requests
        key = st.session_state.gemini_key
        model = st.session_state.gemini_model
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
        # convert messages to gemini format
        contents = []
        for m in msgs:
            role = "user" if m["role"] in ("user", "system") else "model"
            contents.append({"role": role, "parts": [{"text": m["content"]}]})
        r = requests.post(url, json={"contents": contents}, timeout=120)
        if r.status_code != 200:
            raise RuntimeError(f"Gemini error {r.status_code}: {r.text}")
        data = r.json()
        return data["candidates"][0]["content"]["parts"][0]["text"]
    raise ValueError(f"Unknown provider: {provider}")

# ---------------- Sidebar ----------------
with st.sidebar:
    st.title("⚙️ Settings")
    st.session_state.theme = st.radio("Theme", ["dark", "light"], index=0 if st.session_state.theme == "dark" else 1, horizontal=True)
    inject_css(st.session_state.theme)
    st.session_state.llm_provider = st.selectbox("LLM Provider", ["ollama", "openai", "gemini"], index=["ollama", "openai", "gemini"].index(st.session_state.llm_provider))
    if st.session_state.llm_provider == "openai":
        st.session_state.api_key = st.text_input("OpenAI API Key", value=st.session_state.api_key, type="password")
        st.session_state.llm_model = st.text_input("OpenAI Model", value=st.session_state.llm_model)
    elif st.session_state.llm_provider == "ollama":
        st.session_state.ollama_url = st.text_input("Ollama URL", value=st.session_state.ollama_url)
        st.session_state.ollama_model = st.text_input("Ollama Model", value=st.session_state.ollama_model)
        # status
        try:
            import requests
            r = requests.get(st.session_state.ollama_url.rstrip("/") + "/api/tags", timeout=5)
            if r.status_code == 200:
                models = [m["name"] for m in r.json().get("models", [])]
                st.success(f"Ollama online. Models: {', '.join(models) if models else 'none'}")
                if st.session_state.ollama_model not in models:
                    st.warning(f"Model '{st.session_state.ollama_model}' not pulled. Run: ollama pull {st.session_state.ollama_model}")
            else:
                st.error("Ollama not reachable")
        except Exception as e:
            st.error(f"Ollama unavailable: {e}")
            st.info("Install Ollama from https://ollama.com and run `ollama serve`")
    elif st.session_state.llm_provider == "gemini":
        st.session_state.gemini_key = st.text_input("Gemini API Key", value=st.session_state.gemini_key, type="password")
        st.session_state.gemini_model = st.text_input("Gemini Model", value=st.session_state.gemini_model)
    st.session_state.embed_model = st.text_input("Embedding Model", value=st.session_state.embed_model)
    st.divider()
    st.subheader("Retrieval")
    st.session_state.top_k = st.slider("Top-K", 1, 20, st.session_state.top_k)
    st.session_state.threshold = st.slider("Similarity Threshold", 0.0, 1.0, st.session_state.threshold, 0.05)
    st.session_state.chunk_size = st.slider("Chunk Size", 100, 2000, st.session_state.chunk_size, 50)
    st.session_state.chunk_overlap = st.slider("Chunk Overlap", 0, 400, st.session_state.chunk_overlap, 10)
    st.session_state.hybrid = st.checkbox("Hybrid Retrieval", value=st.session_state.hybrid)
    st.session_state.rerank = st.checkbox("Reranking", value=st.session_state.rerank)
    response_modes = ["Auto", "General Chat", "Knowledge Base (RAG)"]
    if st.session_state.response_mode not in response_modes:
        st.session_state.response_mode = "Auto"
    st.selectbox("Response Mode", response_modes, key="response_mode")
    st.checkbox("Persist conversation history", key="conversation_history_enabled")
    st.divider()
    st.subheader("Knowledge Base")
    uploaded = st.file_uploader("Upload documents", type=["pdf", "docx", "txt", "md"], accept_multiple_files=True)
    if st.button("Ingest Documents"):
        if not uploaded:
            st.warning("No files selected")
        else:
            all_chunks, all_meta = [], []
            for f in uploaded:
                text = load_document(f)
                cs = chunk_text(text, st.session_state.chunk_size, st.session_state.chunk_overlap)
                for c in cs:
                    all_chunks.append(c)
                    all_meta.append({"source": f.name})
            build_index(all_chunks, all_meta)
            st.success(f"Indexed {len(all_chunks)} chunks from {len(uploaded)} files")
    st.write(f"Indexed chunks: {len(st.session_state.chunks)}")
    if st.button("Clear Knowledge Base"):
        st.session_state.chunks = []
        st.session_state.metas = []
        st.session_state.faiss_index = None
        st.session_state.bm25 = None
        st.success("Cleared")
    st.divider()
    if st.button("New Independent Chat"):
        st.session_state.messages = []
        st.session_state.history = []
        st.rerun()
    if st.button("Clear Conversation"):
        st.session_state.messages = []
        st.rerun()

# ---------------- Main ----------------
st.title("💬 Advanced RAG Chatbox")
st.caption("Context-free, grounded answers with source transparency.")

# empty state
if not st.session_state.messages:
    st.info("Start a conversation. Upload documents in the sidebar to enable RAG.")
    cols = st.columns(3)
    starters = ["Summarize the uploaded documents", "What are the key points?", "Explain the main topic"]
    for i, s in enumerate(starters):
        if cols[i].button(s):
            st.session_state.messages.append({"role": "user", "content": s})
            st.rerun()

# render chat
for m in st.session_state.messages:
    if m["role"] == "user":
        st.markdown(f'<div class="chat-bubble-user">{m["content"]}</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="chat-bubble-ai">{m["content"]}</div>', unsafe_allow_html=True)
        if m.get("sources"):
            with st.expander("Sources"):
                for src, score in m["sources"]:
                    st.markdown(f'<div class="source-card"><b>{src["source"]}</b> <span class="meta">score={score:.3f}</span><br>{src.get("text","")[:300]}</div>', unsafe_allow_html=True)

# input
prompt = st.chat_input("Ask a question...")
if prompt:
    if not st.session_state.api_key:
        st.error("Missing OpenAI API key")
    else:
        st.session_state.messages.append({"role": "user", "content": prompt})
        # determine mode
        mode = st.session_state.response_mode
        if mode == "Auto":
            route = classify_query(prompt)
        elif mode == "General Chat":
            route = "general"
        else:
            route = "rag"
        retrieved = []
        context = ""
        if route == "rag":
            try:
                retrieved = retrieve(prompt, st.session_state.top_k, st.session_state.threshold, st.session_state.hybrid)
            except Exception as e:
                log.error("retrieve error: %s", e)
                retrieved = []
            ctx_parts = []
            for chunk, meta, score in retrieved:
                ctx_parts.append(f"[Source: {meta.get('source')}] {chunk}")
            context = "\n\n".join(ctx_parts)
        if route == "general" or not context:
            system = "You are a helpful, friendly AI assistant. Answer naturally and helpfully. Use markdown and code blocks when appropriate."
            user_msg = prompt
        else:
            system = (
                "You are a helpful AI assistant. Answer using the provided context when available. "
                "If no relevant context, say the knowledge base lacks sufficient info. Cite sources in brackets. Do not hallucinate."
            )
            user_msg = f"Question: {prompt}\n\nContext:\n{context}"
        history = st.session_state.history if st.session_state.multi_turn else None
        try:
            with st.spinner("Thinking..."):
                answer = llm_chat(system, user_msg, history)
        except Exception as e:
            log.error("llm error: %s", e)
            msg = str(e)
            if "429" in msg or "quota" in msg.lower() or "credit" in msg.lower():
                answer = "OpenAI quota/billing exhausted (HTTP 429). Switch provider to Ollama in Settings sidebar to continue without credits."
            else:
                answer = f"Error: {e}"
        # update history
        if st.session_state.multi_turn:
            st.session_state.history.append({"role": "user", "content": prompt})
            st.session_state.history.append({"role": "assistant", "content": answer})
        # store sources in meta for display
        src_display = []
        for chunk, meta, score in retrieved:
            m = dict(meta)
            m["text"] = chunk
            src_display.append((m, score))
        st.session_state.messages.append({"role": "assistant", "content": answer, "sources": src_display})
        st.rerun()
