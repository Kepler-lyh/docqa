import os
import re
import time
import requests
import numpy as np
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
from pypdf import PdfReader

load_dotenv()
API_KEY = os.getenv("SILICONFLOW_API_KEY", "")
BASE_URL = "https://api.siliconflow.cn/v1"
EMBED_MODEL = "BAAI/bge-m3"
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
CHAT_MODEL = "Qwen/Qwen3-8B"
RECALL_TOP = 10          # 向量召回候选数
FINAL_TOP = 3            # 最终送入大模型的片段数
MIN_SCORE = 0.30         # 仅向量模式的相关度阈值
RERANK_MIN_SCORE = 0.30  # 重排模式的相关度阈值

SYSTEM_PROMPT = """你是企业文档问答助手。只能依据【参考资料】回答用户问题，禁止编造或引入外部知识。
要求：
1. 若参考资料不足以回答，直接回复「文档中未提及该内容，建议联系相关部门确认」，不要猜测。
2. 回答末尾列出引用编号，如 [1]、[2]，与资料编号保持一致。
3. 用简洁的中文分点作答。"""

st.set_page_config(page_title="企业文档智能问答助手", layout="wide")

# 关闭页面滚动回弹与滚动锚定，避免滚到底部后上滚出现回弹
st.markdown(
    """
    <style>
    html, body, .main, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
        overscroll-behavior: none !important;
        overscroll-behavior-y: none !important;
        overflow-anchor: none !important;
        scroll-behavior: auto !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if not API_KEY:
    st.error("请先把 .env.example 复制为 .env，并填入 SILICONFLOW_API_KEY")
    st.stop()


@st.cache_resource
def get_client():
    return OpenAI(api_key=API_KEY, base_url=BASE_URL)


client = get_client()

for key, default in [
    ("chunks", []), ("sources", []), ("vectors", None), ("doc_names", []),
    ("messages", []), ("use_rerank", True),
]:
    if key not in st.session_state:
        st.session_state[key] = default


def read_text(file) -> str:
    if file.name.lower().endswith(".pdf"):
        reader = PdfReader(file)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return file.getvalue().decode("utf-8", errors="ignore")


HEADING_RE = re.compile(r"^(?:[一二三四五六七八九十百]+、|第[一二三四五六七八九十百\d]+[章节]|\d+[.、)])")


def split_text(text: str, size: int = 220, overlap: int = 40) -> list[str]:
    """按段落与标题边界切分，标题始终与正文绑定，避免截断出孤立标题"""
    text = text.replace("\r\n", "\n").strip()
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    units, pending_heading = [], False
    for ln in lines:
        if HEADING_RE.match(ln):
            units.append(ln)
            pending_heading = True
        elif pending_heading and units:
            units[-1] += "\n" + ln
            pending_heading = False
        else:
            units.append(ln)

    chunks, cur = [], []
    for u in units:
        if cur and len("\n".join(cur + [u])) > size:
            chunks.append("\n".join(cur))
            tail, tail_len = [], 0
            for prev in reversed(cur):
                add = len(prev) + (1 if tail else 0)
                if tail_len + add > overlap:
                    break
                tail.insert(0, prev)
                tail_len += add
            cur = tail
        cur.append(u)
        if len(cur) > 1 and len("\n".join(cur)) > size:
            chunks.append("\n".join(cur[:-1]))
            cur = [u]
    if cur:
        chunks.append("\n".join(cur))
    return chunks


def embed(texts: list[str]) -> np.ndarray:
    resp = client.embeddings.create(model=EMBED_MODEL, input=texts)
    return np.array([item.embedding for item in resp.data], dtype="float32")


def rerank(query: str, candidates: list[tuple], top_k: int = FINAL_TOP):
    """用交叉编码器对向量召回的候选片段做精排；接口抖动时重试并自动降级"""
    for attempt in range(1, 4):
        try:
            resp = requests.post(
                BASE_URL + "/rerank",
                headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"},
                json={
                    "model": RERANK_MODEL,
                    "query": query,
                    "documents": [c[0] for c in candidates],
                    "top_n": top_k,
                    "return_documents": False,
                },
                timeout=30,
            )
            if resp.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {resp.status_code}，服务暂时不可用")
            resp.raise_for_status()
            results = resp.json().get("results", [])
            ranked = []
            for r in results:
                c = candidates[r["index"]]
                ranked.append((c[0], float(r.get("relevance_score", r.get("score", 0.0))), c[2]))
            return sorted(ranked, key=lambda x: x[1], reverse=True)
        except Exception as e:
            if attempt == 3:
                st.warning(f"重排服务暂时不可用（{e}），已自动降级为向量召回")
                return sorted(candidates, key=lambda x: x[1], reverse=True)[:top_k]
            time.sleep(attempt * 1.5)


def search(query: str, use_rerank: bool = True, top_k: int = FINAL_TOP):
    qv = embed([query])[0]
    mat = st.session_state["vectors"]
    scores = mat @ qv / (np.linalg.norm(mat, axis=1) * np.linalg.norm(qv) + 1e-8)
    idx = np.argsort(scores)[::-1][:RECALL_TOP if use_rerank else top_k]
    candidates = [
        (st.session_state["chunks"][i], float(scores[i]), st.session_state["sources"][i])
        for i in idx
    ]
    if use_rerank:
        return rerank(query, candidates, top_k)
    return candidates


def show_refs(refs, mode: str):
    with st.expander("查看引用的原文片段"):
        for idx, score, text, source in refs:
            st.markdown(f"**[{idx}] {mode} {score:.2f} · 来源：{source}**")
            st.text(text[:500])


st.title("企业文档智能问答助手")
st.caption("上传文档 → 向量召回 + 重排精排 → 有据作答（附原文出处）")

with st.sidebar:
    st.header("1. 上传知识文档")
    files = st.file_uploader(
        "支持 txt / md / pdf，可一次多选",
        type=["txt", "md", "pdf"],
        accept_multiple_files=True,
    )
    cur_names = [f.name for f in files] if files else []
    if cur_names != st.session_state["doc_names"]:
        if not cur_names:
            st.session_state.update(
                chunks=[], sources=[], vectors=None, doc_names=[], messages=[]
            )
        else:
            with st.spinner("正在解析并构建向量索引..."):
                chunks, sources = [], []
                for f in files:
                    parts = split_text(read_text(f))
                    chunks.extend(parts)
                    sources.extend([f.name] * len(parts))
                if not chunks:
                    st.error("未能提取到文字，请换一份文本型 PDF 或 txt 文件")
                else:
                    st.session_state["chunks"] = chunks
                    st.session_state["sources"] = sources
                    st.session_state["vectors"] = embed(chunks)
                    st.session_state["doc_names"] = cur_names
                    st.session_state["messages"] = []
                    st.success(f"已索引 {len(chunks)} 个片段（{len(cur_names)} 份文档）")
    if st.session_state["doc_names"]:
        st.info(
            "当前文档：" + "、".join(st.session_state["doc_names"])
            + f"\n总片段数：{len(st.session_state['chunks'])}"
        )

    st.header("2. 检索策略")
    use_rerank = st.checkbox(
        "启用重排精排（BGE-Reranker）",
        value=st.session_state["use_rerank"],
        help="勾选：向量召回 Top10 后重排取 Top3；取消：仅向量召回 Top3",
    )
    st.session_state["use_rerank"] = use_rerank
    if st.button("清空对话"):
        st.session_state["messages"] = []

if st.session_state["vectors"] is None:
    st.info("请先在左侧上传一份文档，例如员工手册、产品说明或课程资料。")
else:
    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("refs"):
                show_refs(msg["refs"], msg.get("mode", "相关度"))

    query = st.chat_input("针对文档提问，例如：年假怎么申请？")
    if query:
        st.session_state["messages"].append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)
        with st.chat_message("assistant"):
            mode = "重排得分" if use_rerank else "向量相似度"
            threshold = RERANK_MIN_SCORE if use_rerank else MIN_SCORE
            with st.spinner("检索并生成中..."):
                hits = search(query, use_rerank=use_rerank)
                if not hits or hits[0][1] < threshold:
                    answer = "文档中未提及该内容，建议联系相关部门确认。"
                    refs = []
                else:
                    ref_block = "\n\n".join(
                        f"[{i + 1}]（来源：{src}）\n{t}"
                        for i, (t, s, src) in enumerate(hits)
                    )
                    resp = client.chat.completions.create(
                        model=CHAT_MODEL,
                        temperature=0.2,
                        messages=[
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": f"【参考资料】\n{ref_block}\n\n【用户问题】\n{query}"},
                        ],
                    )
                    answer = resp.choices[0].message.content
                    refs = [(i + 1, s, t, src) for i, (t, s, src) in enumerate(hits)]
            st.markdown(answer)
            if refs:
                show_refs(refs, mode)
        st.session_state["messages"].append(
            {"role": "assistant", "content": answer, "refs": refs, "mode": mode}
        )
