"""RAG 检索效果评测：对比「仅向量召回 Top-3」与「向量召回 Top-10 + 重排 Top-3」"""
import os
import re
import sys
import time
import requests
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

sys.stdout.reconfigure(encoding="utf-8")
load_dotenv()

API_KEY = os.getenv("SILICONFLOW_API_KEY", "")
BASE_URL = "https://api.siliconflow.cn/v1"
EMBED_MODEL = "BAAI/bge-m3"
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
# 现行手册 + 已废止的旧版制度（模拟真实企业中的干扰文档 / 新旧版本冲突）
DOC_PATHS = ["sample_员工手册.txt", "sample_旧版制度_已废止.txt"]

if not API_KEY:
    print("请先在 .env 中填写 SILICONFLOW_API_KEY")
    sys.exit(1)

client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

# 20 道测试题：(问题, 答案必须出现的关键词列表)
QUESTIONS = [
    ("年假怎么申请？能休几天？", ["5 天", "提前 3 个工作日"]),
    ("入职满四年年假几天？", ["10 天"]),
    ("工作满六年年假有几天？", ["15 天"]),
    ("没休完的年假能结转到明年吗？", ["结转", "3 月 31 日"]),
    ("弹性工作制几点上班？", ["9:00", "10:00"]),
    ("午休时间是什么时候？", ["12:00", "13:30"]),
    ("每月迟到几次以内不扣款？", ["3 次", "15 分钟"]),
    ("出差去深圳住宿标准是多少？", ["500 元"]),
    ("出差去成都住宿上限多少？", ["350 元"]),
    ("住宿超标需要谁批准？", ["书面说明", "总经理"]),
    ("发票最晚多久内提交？", ["30 天"]),
    ("报销款什么时候统一打款？", ["每月 15 日"]),
    ("试用期多久，转正要提前多久交总结？", ["3 个月", "10 天", "工作总结"]),
    ("生日福利和团建预算分别是多少？", ["200 元", "150 元"]),
    ("加班怎么申请，调休多久内用完？", ["OA", "3 个月内"]),
    ("办公耗材每月额度多少？", ["50 元"]),
    ("每年培训预算多少？外部培训后要分享多久？", ["2000 元", "1 小时"]),
    ("离开工位多久应主动锁屏？", ["5 分钟"]),
    ("主动离职要提前几天通知？", ["提前 30 天"]),
    ("会议室单次预约最长多久？", ["4 小时"]),
]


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


FALLBACK_COUNT = 0


def rerank(query: str, candidates: list[str], top_k: int = 3) -> list[str]:
    """调用重排接口；遇到 429/5xx 自动重试，仍失败则降级为向量 Top-k"""
    global FALLBACK_COUNT
    for attempt in range(1, 4):
        try:
            resp = requests.post(
                BASE_URL + "/rerank",
                headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"},
                json={
                    "model": RERANK_MODEL,
                    "query": query,
                    "documents": candidates,
                    "top_n": top_k,
                    "return_documents": False,
                },
                timeout=30,
            )
            if resp.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {resp.status_code}，服务暂时不可用")
            resp.raise_for_status()
            results = resp.json().get("results", [])
            return [candidates[r["index"]] for r in results]
        except Exception as e:
            if attempt == 3:
                FALLBACK_COUNT += 1
                print(f"  ! 重排降级为向量 Top-{top_k}（{e}）")
                return candidates[:top_k]
            time.sleep(attempt * 1.5)


def hit(top_chunks: list[str], keywords: list[str]) -> bool:
    merged = "\n".join(top_chunks)
    return all(k in merged for k in keywords)


def main():
    chunks = []
    for path in DOC_PATHS:
        with open(path, encoding="utf-8") as f:
            chunks.extend(split_text(f.read()))
    print(f"评测场景：现行手册 + 已废止旧版制度（干扰文档），共切分 {len(chunks)} 个片段")
    print("标准答案均以《sample_员工手册.txt》现行版为准\n")
    vectors = embed(chunks)
    norms = np.linalg.norm(vectors, axis=1)

    base_hits, rerank_hits = [], []
    t0 = time.time()
    for i, (q, keywords) in enumerate(QUESTIONS, 1):
        qv = embed([q])[0]
        scores = vectors @ qv / (norms * np.linalg.norm(qv) + 1e-8)
        top3_idx = np.argsort(scores)[::-1][:3]
        top10_idx = np.argsort(scores)[::-1][:10]

        base_chunks = [chunks[j] for j in top3_idx]
        rerank_chunks = rerank(q, [chunks[j] for j in top10_idx], top_k=3)

        h_base = hit(base_chunks, keywords)
        h_rerank = hit(rerank_chunks, keywords)
        base_hits.append(h_base)
        rerank_hits.append(h_rerank)
        print(f"{i:2d}. {'OK ' if h_base else 'MISS'} / {'OK ' if h_rerank else 'MISS'}  {q}")
        time.sleep(0.3)  # 轻微限速，避免触发免费接口限流

    n = len(QUESTIONS)
    print("\n" + "=" * 52)
    print(f"仅向量召回 Top-3          Hit@3 = {sum(base_hits)}/{n} ({sum(base_hits)/n:.0%})")
    print(f"向量召回 Top-10 + 重排    Hit@3 = {sum(rerank_hits)}/{n} ({sum(rerank_hits)/n:.0%})")
    print(f"降级次数：{FALLBACK_COUNT}/{n}（重排接口临时不可用自动回退向量召回）")
    print(f"总耗时：{time.time() - t0:.1f} 秒")
    print("=" * 52)


if __name__ == "__main__":
    main()
