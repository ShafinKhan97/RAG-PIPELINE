import streamlit as st
import os
import tempfile
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
import pymongo
import bcrypt
from datetime import datetime

# ── Environment ──────────────────────────────────────────────────────────────
load_dotenv()
HAS_OPENAI_KEY  = bool(os.getenv("OPENAI_API_KEY"))
HAS_GEMINI_KEY  = bool(os.getenv("GOOGLE_API_KEY"))
MONGODB_URI     = os.getenv("MONGODB_URI", "mongodb://localhost:27017")

# ── Database ──────────────────────────────────────────────────────────────────
client    = pymongo.MongoClient(MONGODB_URI)
db        = client["rag_system"]
users_col = db["users"]
chats_col = db["chat_history"]

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="InsightPDF", page_icon="📝", layout="wide")

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

/* ── Hide Streamlit chrome ── */
#MainMenu, header, footer,
[data-testid="stToolbar"],
[data-testid="stDecoration"],
[data-testid="stHeader"] { display: none !important; }

/* ── Base ── */
html, body, .stApp {
    font-family: 'Inter', sans-serif !important;
    background: #f0f4ff !important;
    color: #1e293b !important;
}
.block-container { padding: 2rem 1rem 0 1rem !important; max-width: 100% !important; }

/* ── Auth card wrapper ── */
.card-wrap {
    display: flex;
    justify-content: center;
    padding-top: 6vh;
}
.card {
    background: #ffffff;
    border-radius: 18px;
    padding: 2.8rem 3rem;
    width: 420px;
    box-shadow: 0 8px 40px rgba(37,99,235,0.15);
    border: 1px solid #dbeafe;
}
.card-logo {
    font-size: 1.7rem;
    font-weight: 800;
    color: #2563eb;
    text-align: center;
    margin-bottom: 0.2rem;
    letter-spacing: -0.03em;
}
.card-sub {
    font-size: 0.8rem;
    color: #64748b;
    text-align: center;
    margin-bottom: 1.8rem;
}
.card-title {
    font-size: 1.3rem;
    font-weight: 700;
    color: #0f172a;
    margin-bottom: 1.4rem;
}

/* ── Inputs ── */
[data-testid="stTextInput"] label {
    font-size: 0.82rem !important;
    font-weight: 600 !important;
    color: #374151 !important;
    margin-bottom: 4px !important;
}
[data-testid="stTextInput"] input {
    background: #f8fafc !important;
    border: 1.5px solid #cbd5e1 !important;
    border-radius: 8px !important;
    color: #0f172a !important;
    font-size: 0.95rem !important;
    padding: 0.65rem 0.9rem !important;
    box-shadow: none !important;
    caret-color: #2563eb !important;
}
[data-testid="stTextInput"] input:focus {
    border-color: #2563eb !important;
    box-shadow: 0 0 0 3px rgba(37,99,235,0.12) !important;
    background: #fff !important;
}

/* ── Buttons ── */
.stButton > button {
    border-radius: 8px !important;
    font-weight: 700 !important;
    font-size: 0.95rem !important;
    padding: 0.65rem 1rem !important;
    width: 100% !important;
    transition: all .2s ease !important;
    cursor: pointer !important;
    margin-top: 0.4rem !important;
}
/* Primary */
.stButton > button:first-child {
    background: #2563eb !important;
    color: #fff !important;
    border: none !important;
}
.stButton > button:first-child:hover {
    background: #1d4ed8 !important;
    box-shadow: 0 4px 14px rgba(37,99,235,0.35) !important;
}
/* Secondary */
.stButton > button:not(:first-child) {
    background: transparent !important;
    color: #2563eb !important;
    border: 1.5px solid #bfdbfe !important;
}
.stButton > button:not(:first-child):hover {
    background: #eff6ff !important;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: #1e3a8a !important;
    border-right: none !important;
}
section[data-testid="stSidebar"] * { color: #e0e7ff !important; }
section[data-testid="stSidebar"] .stButton > button:first-child {
    background: #3b82f6 !important;
}

/* ── Chat ── */
.stChatMessage {
    background: #fff !important;
    border: 1px solid #e2e8f0 !important;
    border-radius: 14px !important;
    padding: 1.2rem 1.4rem !important;
    margin-bottom: 1rem !important;
    box-shadow: 0 1px 6px rgba(0,0,0,0.05) !important;
}
[data-testid="stChatMessageUser"] {
    background: #eff6ff !important;
    border-left: 4px solid #2563eb !important;
}
</style>
""", unsafe_allow_html=True)

# ── Session state ─────────────────────────────────────────────────────────────
for key, val in {
    "messages": [], "vectorstore": None, "current_file": None,
    "logged_in": False, "user_id": None, "username": None, "auth_mode": "login"
}.items():
    if key not in st.session_state:
        st.session_state[key] = val

# ── Auth helpers ──────────────────────────────────────────────────────────────
def hash_pw(p):   return bcrypt.hashpw(p.encode(), bcrypt.gensalt())
def check_pw(p,h): return bcrypt.checkpw(p.encode(), h)

def login_user(email, pw):
    u = users_col.find_one({"email": email})
    if u and check_pw(pw, u["password"]):
        st.session_state.update(logged_in=True, user_id=str(u["_id"]), username=email)
        load_history()
        return True
    return False

def signup_user(email, pw):
    if users_col.find_one({"email": email}): return False
    users_col.insert_one({"email": email, "password": hash_pw(pw), "created_at": datetime.now()})
    return True

def load_history():
    rows = chats_col.find({"user_id": st.session_state.user_id}).sort("timestamp", 1)
    st.session_state.messages = [{"role": r["role"], "content": r["content"],
                                   "sources": r.get("sources", [])} for r in rows]

def save_msg(role, content, sources=None):
    if st.session_state.user_id:
        chats_col.insert_one({"user_id": st.session_state.user_id, "role": role,
                               "content": content, "sources": sources or [],
                               "timestamp": datetime.now()})

def logout():
    st.session_state.update(logged_in=False, user_id=None, username=None,
                             messages=[], vectorstore=None, current_file=None)

def clear_chat():
    st.session_state.messages = []
    if st.session_state.user_id:
        chats_col.delete_many({"user_id": st.session_state.user_id})

# ── PDF processor ─────────────────────────────────────────────────────────────
def process_pdf(uploaded_file):
    with st.spinner(f"Processing {uploaded_file.name}…"):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as f:
            f.write(uploaded_file.getvalue())
            tmp = f.name
        try:
            docs   = PyPDFLoader(tmp).load()
            chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200).split_documents(docs)
            emb    = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
            vs     = Chroma.from_documents(chunks, emb, persist_directory="./chroma_db")
            st.session_state.vectorstore   = vs
            st.session_state.current_file  = uploaded_file.name
            st.session_state.messages      = []
            st.success(f"✅ {uploaded_file.name} — {len(chunks)} chunks indexed!")
        except Exception as e:
            st.error(f"Error: {e}")
        finally:
            try: os.remove(tmp)
            except: pass

# ══════════════════════════════════════════════════════════════════════════════
#  LOGIN / SIGNUP PAGE
# ══════════════════════════════════════════════════════════════════════════════
if not st.session_state.logged_in:
    _, mid, _ = st.columns([1, 1.2, 1])
    with mid:
        st.markdown("""
        <div class="card-logo">📝 InsightPDF</div>
        <div class="card-sub">AI-Powered Document Intelligence</div>
        """, unsafe_allow_html=True)

        if st.session_state.auth_mode == "login":
            st.markdown('<div class="card-title">Welcome back</div>', unsafe_allow_html=True)
            email = st.text_input("Email address", key="l_email")
            pw    = st.text_input("Password", type="password", key="l_pw")
            if st.button("Log In", key="do_login"):
                if login_user(email, pw):
                    st.rerun()
                else:
                    st.error("Invalid email or password")
            st.markdown("---")
            if st.button("Create new account →", key="go_signup"):
                st.session_state.auth_mode = "signup"
                st.rerun()
        else:
            st.markdown('<div class="card-title">Create your account</div>', unsafe_allow_html=True)
            email = st.text_input("Email address", key="s_email")
            pw    = st.text_input("Password", type="password", key="s_pw")
            if st.button("Sign Up", key="do_signup"):
                if signup_user(email, pw):
                    st.session_state.auth_mode = "login"
                    st.success("Account created! Please log in.")
                    st.rerun()
                else:
                    st.error("That email is already registered")
            st.markdown("---")
            if st.button("← Back to Log In", key="go_login"):
                st.session_state.auth_mode = "login"
                st.rerun()

# ══════════════════════════════════════════════════════════════════════════════
#  MAIN APP
# ══════════════════════════════════════════════════════════════════════════════
else:
    # Sidebar
    with st.sidebar:
        st.markdown(f"### 👋 {st.session_state.username}")
        st.divider()
        st.subheader("📄 Document Upload")
        uploaded = st.file_uploader("Upload a PDF", type="pdf")
        if uploaded and uploaded.name != st.session_state.current_file:
            process_pdf(uploaded)
        if st.session_state.current_file:
            st.info(f"**Active:** {st.session_state.current_file}")
        st.divider()
        if st.button("🚪 Logout"):
            logout(); st.rerun()
        st.button("🗑 Clear Chat", on_click=clear_chat)

    # Header
    st.markdown("## 📝 InsightPDF")
    st.caption("Ask questions about your PDF and get AI-powered answers with source citations.")

    if not st.session_state.vectorstore:
        st.info("👈 Upload a PDF in the sidebar to begin.")
    else:
        # Display history
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("sources"):
                    with st.expander("View Sources"):
                        for i, s in enumerate(msg["sources"]):
                            pg = s.get("metadata", {}).get("page", "?") if isinstance(s, dict) else s.metadata.get("page", "?")
                            ct = s.get("page_content", "") if isinstance(s, dict) else s.page_content
                            st.markdown(f"**Source {i+1}** (Page {pg}):\n_{ct}_")
                            st.divider()

        # Chat input
        if prompt := st.chat_input("Ask a question about your document…"):
            st.session_state.messages.append({"role": "user", "content": prompt})
            save_msg("user", prompt)
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                with st.spinner("Thinking…"):
                    try:
                        if HAS_GEMINI_KEY:
                            llm = ChatGoogleGenerativeAI(model="gemini-flash-latest", temperature=0)
                        elif HAS_OPENAI_KEY:
                            llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
                        else:
                            st.error("No API key found."); st.stop()

                        system_prompt = (
                            "You are a helpful assistant for question-answering tasks. "
                            "Use ONLY the retrieved context to answer. "
                            "If the answer is not in the context, say you don't know.\n\n"
                            "Context: {context}"
                        )
                        prompt_tpl = ChatPromptTemplate.from_messages([
                            ("system", system_prompt), ("human", "{input}")
                        ])
                        qa_chain  = create_stuff_documents_chain(llm, prompt_tpl)
                        retriever = st.session_state.vectorstore.as_retriever(
                            search_type="similarity", search_kwargs={"k": 4})
                        response  = create_retrieval_chain(retriever, qa_chain).invoke({"input": prompt})
                        answer    = response["answer"]
                        sources   = response["context"]
                        ser_src   = [{"page_content": s.page_content, "metadata": s.metadata} for s in sources]

                        st.markdown(answer)
                        if sources:
                            with st.expander("View Sources"):
                                for i, s in enumerate(sources):
                                    st.markdown(f"**Source {i+1}** (Page {s.metadata.get('page','?')}):\n_{s.page_content}_")
                                    st.divider()

                        st.session_state.messages.append({"role": "assistant", "content": answer, "sources": ser_src})
                        save_msg("assistant", answer, ser_src)
                    except Exception as e:
                        st.error(f"Error generating answer: {e}")
