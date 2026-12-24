import os
import numpy as np
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
from pypdf import PdfReader

load_dotenv()
API_KEY = os.getenv("SILICONFLOW_API_KEY", "")
BASE_URL = "https://api.siliconflow.cn/v1"
EMBED_MODEL = "BAAI/bge-m3"
CHAT_MODEL = "Qwen/Qwen3-8B"
MIN_SCORE = 0.30  # 相似度阈值，低于此值视为文档中未提及，可按实际文档微调

SYSTEM_PROMPT = """你是企业文档问答助手。只能依据【参考资料】回答用户问题，禁止编造或引入外部知识。
要求：
1. 若参考资料不足以回答，直接回复「文档中未提及该内容，建议联系相关部门确认」，不要猜测。
2. 回答末尾列出引用编号，如 [1]、[2]，与资料编号保持一致。
3. 用简洁的中文分点作答。"""

st.set_page_config(page_title="企业文档智能问答助手", layout="wide")

if not API_KEY:
    st.error("请先把 .env.example 复制为 .env，并填入 SILICONFLOW_API_KEY")
    st.stop()


@st.cache_resource
def get_client():
    return OpenAI(api_key=API_KEY, base_url=BASE_URL)


client = get_client()

for key, default in [("chunks", []), ("vectors", None), ("doc_name", ""), ("messages", [])]:
    if key not in st.session_state:
        st.session_state[key] = default


def read_text(file) -> str:
    if file.name.lower().endswith(".pdf"):
        reader = PdfReader(file)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return file.getvalue().decode("utf-8", errors="ignore")


def split_text(text: str, size: int = 380, overlap: int = 60) -> list[str]:
    text = text.replace("\r\n", "\n").strip()
    chunks, start = [], 0
    while start < len(text):
        piece = text[start:start + size].strip()
        if piece:
            chunks.append(piece)
        if start + size >= len(text):
            break
        start += size - overlap
    return chunks


def embed(texts: list[str]) -> np.ndarray:
    resp = client.embeddings.create(model=EMBED_MODEL, input=texts)
    return np.array([item.embedding for item in resp.data], dtype="float32")


def search(query: str, top_k: int = 3):
    qv = embed([query])[0]
    mat = st.session_state["vectors"]
    scores = mat @ qv / (np.linalg.norm(mat, axis=1) * np.linalg.norm(qv) + 1e-8)
    idx = np.argsort(scores)[::-1][:top_k]
    return [(st.session_state["chunks"][i], float(scores[i])) for i in idx]


def show_refs(refs):
    with st.expander("查看引用的原文片段"):
        for idx, score, text in refs:
            st.markdown(f"**[{idx}] 相似度 {score:.2f}**")
            st.text(text[:500])


st.title("企业文档智能问答助手")
st.caption("上传文档 → 语义检索 → 有据作答（附原文出处）")

with st.sidebar:
    st.header("1. 上传知识文档")
    file = st.file_uploader("支持 txt / md / pdf", type=["txt", "md", "pdf"])
    if file is not None and file.name != st.session_state["doc_name"]:
        with st.spinner("正在解析并构建向量索引..."):
            chunks = split_text(read_text(file))
            if not chunks:
                st.error("未能提取到文字，请换一份文本型 PDF 或 txt 文件")
            else:
                st.session_state["chunks"] = chunks
                st.session_state["vectors"] = embed(chunks)
                st.session_state["doc_name"] = file.name
                st.session_state["messages"] = []
                st.success(f"已索引 {len(chunks)} 个片段")
    if st.session_state["doc_name"]:
        st.info(f"当前文档：{st.session_state['doc_name']}\n片段数：{len(st.session_state['chunks'])}")
        if st.button("清空对话"):
            st.session_state["messages"] = []

if st.session_state["vectors"] is None:
    st.info("请先在左侧上传一份文档，例如员工手册、产品说明或课程资料。")
else:
    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("refs"):
                show_refs(msg["refs"])

    query = st.chat_input("针对文档提问，例如：年假怎么申请？")
    if query:
        st.session_state["messages"].append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)
        with st.chat_message("assistant"):
            with st.spinner("检索并生成中..."):
                hits = search(query)
                if hits[0][1] < MIN_SCORE:
                    answer = "文档中未提及该内容，建议联系相关部门确认。"
                    refs = []
                else:
                    ref_block = "\n\n".join(f"[{i + 1}] {t}" for i, (t, s) in enumerate(hits))
                    resp = client.chat.completions.create(
                        model=CHAT_MODEL,
                        temperature=0.2,
                        messages=[
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": f"【参考资料】\n{ref_block}\n\n【用户问题】\n{query}"},
                        ],
                    )
                    answer = resp.choices[0].message.content
                    refs = [(i + 1, s, t) for i, (t, s) in enumerate(hits)]
            st.markdown(answer)
            if refs:
                show_refs(refs)
        st.session_state["messages"].append({"role": "assistant", "content": answer, "refs": refs})
