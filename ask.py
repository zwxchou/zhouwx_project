import os
import re
import subprocess
import sys
from pathlib import Path

import requests
import streamlit as st
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

load_dotenv()

DEFAULT_DB_DIR = "db"
SEARCH_TYPE_OPTIONS = {
    "多样化检索（推荐）": "mmr",
    "相似度检索": "similarity",
}

SYSTEM_PROMPT = """你是一个法规与内控知识库问答助手。

请按照“先内部知识库、再外部联网资料”的顺序回答用户问题，并遵守以下规则：
1. 优先使用内部知识库资料；只有内部资料不足、过旧或需要补充时，才使用外部联网资料。
2. 不要编造法规名称、条文编号、页码、文件名、网址或发布时间。
3. 如果内部知识库与外部资料存在差异，请明确指出差异，并提醒用户核验正式原文。
4. 回答应结构清晰，适合用于合规、审计、风控或信息科技治理场景。
5. 答案末尾必须列出“参考来源”，区分“知识库来源”和“外部来源”。

内部知识库资料：
{knowledge_context}

外部联网资料：
{web_context}
"""

FOLLOW_UP_PROMPT = """你是一个法规检索规划助手。

请基于用户原始问题和已检索到的资料，生成下一跳检索问题。
要求：
1. 只生成与原始问题直接相关、能补足证据链的问题。
2. 优先覆盖：适用范围、定义、监管要求、流程/控制点、责任主体、例外情形、外部最新依据。
3. 不要重复原始问题，不要生成泛泛的问题。
4. 每行一个问题，不要编号，不要解释。
5. 最多生成 {max_queries} 条。

原始问题：
{question}

已检索资料摘要：
{context}
"""


def get_required_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise ValueError(f"缺少环境变量 {name}，请在 .env 文件中配置。")
    return value


@st.cache_resource(show_spinner=False)
def get_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3"),
        api_key=get_required_env("SILICONFLOW_API_KEY"),
        base_url=os.getenv("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1"),
    )


@st.cache_resource(show_spinner=False)
def get_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model=os.getenv("CHAT_MODEL", "deepseek-chat"),
        api_key=get_required_env("DEEPSEEK_API_KEY"),
        base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        temperature=float(os.getenv("CHAT_TEMPERATURE", "0")),
    )


@st.cache_resource(show_spinner=False)
def get_vectorstore(db_dir: str) -> Chroma:
    if not Path(db_dir).exists():
        raise FileNotFoundError(f"未找到知识库目录 {db_dir}，请先运行：python ingest.py")
    return Chroma(
        persist_directory=db_dir,
        embedding_function=get_embeddings(),
    )


def parse_questions(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip()]


def format_source(doc) -> str:
    source = Path(doc.metadata.get("source", "未知来源")).name
    page = doc.metadata.get("page")
    article = doc.metadata.get("article")
    chunk_index = doc.metadata.get("chunk_in_article")
    chunk_total = doc.metadata.get("chunk_count_in_article")

    parts = [source]
    if page is not None:
        parts.append(f"第 {int(page) + 1} 页")
    if article:
        parts.append(str(article))
    if doc.metadata.get("ocr"):
        parts.append("OCR")
    if chunk_total and int(chunk_total) > 1:
        parts.append(f"条内片段 {chunk_index}/{chunk_total}")
    return "，".join(parts)


def doc_key(doc) -> tuple:
    return (
        doc.metadata.get("source", ""),
        doc.metadata.get("page", ""),
        doc.metadata.get("article", ""),
        " ".join(doc.page_content.split())[:180],
    )


def dedupe_docs(docs) -> list:
    seen = set()
    unique = []
    for doc in docs:
        key = doc_key(doc)
        if key in seen:
            continue
        seen.add(key)
        unique.append(doc)
    return unique


def dedupe_web_results(results: list[dict]) -> list[dict]:
    seen = set()
    unique = []
    for result in results:
        key = result.get("url") or result.get("title") or result.get("content", "")[:120]
        if key in seen:
            continue
        seen.add(key)
        unique.append(result)
    return unique


def format_knowledge_docs(docs) -> str:
    if not docs:
        return "未检索到内部知识库资料。"

    blocks = []
    for index, doc in enumerate(docs, 1):
        blocks.append(
            "\n".join(
                [
                    f"[知识库 {index}]",
                    f"来源：{format_source(doc)}",
                    "内容：",
                    doc.page_content.strip(),
                ]
            )
        )
    return "\n\n".join(blocks)


def format_web_results(results: list[dict]) -> str:
    if not results:
        return "未检索到外部联网资料。"

    blocks = []
    for index, result in enumerate(results, 1):
        blocks.append(
            "\n".join(
                [
                    f"[外部 {index}]",
                    f"标题：{result['title']}",
                    f"网址：{result['url']}",
                    f"搜索来源：{result['source']}",
                    "摘要：",
                    result["content"],
                ]
            )
        )
    return "\n\n".join(blocks)


def retrieve_knowledge(db_dir: str, query: str, top_k: int, search_type: str):
    vectorstore = get_vectorstore(db_dir)
    search_kwargs = {"k": top_k}
    if search_type == "mmr":
        search_kwargs["fetch_k"] = max(top_k * 4, 20)
    retriever = vectorstore.as_retriever(search_type=search_type, search_kwargs=search_kwargs)
    return retriever.invoke(query)


def search_tavily(query: str, max_results: int) -> list[dict]:
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        return []

    response = requests.post(
        "https://api.tavily.com/search",
        json={
            "api_key": api_key,
            "query": query,
            "search_depth": "advanced",
            "max_results": max_results,
            "include_answer": False,
            "include_raw_content": False,
        },
        timeout=20,
    )
    response.raise_for_status()
    return [
        {
            "title": item.get("title", "未命名网页"),
            "url": item.get("url", ""),
            "content": item.get("content", ""),
            "source": "Tavily",
            "query": query,
        }
        for item in response.json().get("results", [])
    ]


def search_serper(query: str, max_results: int) -> list[dict]:
    api_key = os.getenv("SERPER_API_KEY")
    if not api_key:
        return []

    response = requests.post(
        "https://google.serper.dev/search",
        headers={"X-API-KEY": api_key, "Content-Type": "application/json"},
        json={"q": query, "num": max_results, "hl": "zh-cn"},
        timeout=20,
    )
    response.raise_for_status()
    return [
        {
            "title": item.get("title", "未命名网页"),
            "url": item.get("link", ""),
            "content": item.get("snippet", ""),
            "source": "Serper",
            "query": query,
        }
        for item in response.json().get("organic", [])
    ]


def search_web(query: str, max_results: int) -> tuple[list[dict], str | None]:
    if os.getenv("TAVILY_API_KEY"):
        return search_tavily(query, max_results), None
    if os.getenv("SERPER_API_KEY"):
        return search_serper(query, max_results), None
    return [], "未配置 TAVILY_API_KEY 或 SERPER_API_KEY，已跳过外部联网搜索。"


def summarize_context_for_follow_up(knowledge_docs, web_results, max_chars: int = 3500) -> str:
    knowledge_text = format_knowledge_docs(knowledge_docs)
    web_text = format_web_results(web_results)
    return (knowledge_text + "\n\n" + web_text)[:max_chars]


def parse_follow_up_queries(text: str, original_question: str, max_queries: int) -> list[str]:
    queries = []
    original = original_question.strip()
    for line in text.splitlines():
        line = re.sub(r"^\s*[-*（(]?\d+[).、）]?\s*", "", line).strip()
        line = line.strip("「」“”\"'")
        if not line or line == original:
            continue
        if line not in queries:
            queries.append(line)
        if len(queries) >= max_queries:
            break
    return queries


def generate_follow_up_queries(question: str, knowledge_docs, web_results, max_queries: int) -> list[str]:
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", FOLLOW_UP_PROMPT),
            ("human", "请生成下一跳检索问题。"),
        ]
    )
    messages = prompt.invoke(
        {
            "question": question,
            "context": summarize_context_for_follow_up(knowledge_docs, web_results),
            "max_queries": max_queries,
        }
    )
    response = get_llm().invoke(messages).content
    return parse_follow_up_queries(response, question, max_queries)


def run_search_pipeline(
    question: str,
    db_dir: str,
    top_k: int,
    search_type: str,
    use_web: bool,
    web_results_count: int,
    use_multi_hop: bool,
    max_hops: int,
    follow_up_count: int,
):
    knowledge_docs = []
    web_results = []
    warnings = []
    search_plan = [{"hop": 0, "query": question, "reason": "原始问题"}]
    pending_queries = [question]
    searched_queries = set()

    for hop in range(max_hops + 1):
        current_queries = [query for query in pending_queries if query not in searched_queries]
        pending_queries = []
        if not current_queries:
            break

        for query in current_queries:
            searched_queries.add(query)
            knowledge_docs.extend(retrieve_knowledge(db_dir, query, top_k, search_type))
            if use_web:
                results, warning = search_web(query, web_results_count)
                web_results.extend(results)
                if warning and warning not in warnings:
                    warnings.append(warning)

        knowledge_docs = dedupe_docs(knowledge_docs)
        web_results = dedupe_web_results(web_results)

        if not use_multi_hop or hop >= max_hops:
            break

        follow_ups = generate_follow_up_queries(question, knowledge_docs, web_results, follow_up_count)
        for follow_up in follow_ups:
            if follow_up in searched_queries:
                continue
            pending_queries.append(follow_up)
            search_plan.append({"hop": hop + 1, "query": follow_up, "reason": "模型生成的补充检索"})

    return knowledge_docs, web_results, warnings, search_plan


def answer_question(question: str, knowledge_docs, web_results) -> str:
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", "{question}"),
        ]
    )
    messages = prompt.invoke(
        {
            "question": question,
            "knowledge_context": format_knowledge_docs(knowledge_docs),
            "web_context": format_web_results(web_results),
        }
    )
    return get_llm().invoke(messages).content


def render_search_plan(search_plan: list[dict]) -> None:
    with st.expander("多跳检索路径", expanded=False):
        for item in search_plan:
            st.markdown(f"**第 {item['hop']} 跳**：{item['query']}")
            st.caption(item["reason"])


def render_sources(knowledge_docs, web_results) -> None:
    with st.expander("知识库来源", expanded=False):
        if not knowledge_docs:
            st.info("未检索到内部知识库资料。")
        for index, doc in enumerate(knowledge_docs, 1):
            st.markdown(f"**{index}. {format_source(doc)}**")
            st.caption(" ".join(doc.page_content.split())[:300])

    with st.expander("外部来源", expanded=False):
        if not web_results:
            st.info("未使用或未检索到外部联网资料。")
        for index, item in enumerate(web_results, 1):
            title = item["title"] or item["url"] or "未命名网页"
            url = item["url"]
            st.markdown(f"**{index}. [{title}]({url})**" if url else f"**{index}. {title}**")
            if item.get("query"):
                st.caption(f"检索问题：{item['query']}")
            st.caption(item["content"])


def main() -> None:
    st.set_page_config(page_title="法规 RAG 问答", page_icon="⚖️", layout="wide")
    st.title("法规 RAG 问答")

    with st.sidebar:
        st.subheader("检索设置")
        db_dir = st.text_input(
            "知识库目录",
            value=DEFAULT_DB_DIR,
            help="这里填写 ingest.py 构建出来的本地知识库目录，默认是 db。",
        )
        top_k = st.slider("知识库检索数量", min_value=1, max_value=20, value=6)
        search_type_label = st.selectbox(
            "知识库检索方式",
            options=list(SEARCH_TYPE_OPTIONS.keys()),
            index=0,
            help="多样化检索会减少重复片段；相似度检索会优先返回最接近问题的片段。",
        )
        search_type = SEARCH_TYPE_OPTIONS[search_type_label]
        st.caption("知识库目录是本地向量数据库保存位置；运行 ingest.py 后会生成默认目录 db。")

        use_web = st.toggle("启用外部联网搜索", value=True)
        web_results_count = st.slider("外部搜索结果数", min_value=1, max_value=10, value=5)

        st.subheader("多跳搜索")
        use_multi_hop = st.toggle(
            "启用多跳搜索",
            value=True,
            help="先查原始问题，再根据已命中资料自动生成补充检索问题。",
        )
        max_hops = st.slider("最大补充跳数", min_value=1, max_value=3, value=2, disabled=not use_multi_hop)
        follow_up_count = st.slider("每跳生成问题数", min_value=1, max_value=5, value=2, disabled=not use_multi_hop)

        st.subheader("搜索密钥")
        if os.getenv("TAVILY_API_KEY"):
            st.success("已配置 Tavily")
        elif os.getenv("SERPER_API_KEY"):
            st.success("已配置 Serper")
        else:
            st.warning("未配置 Tavily/Serper，外部搜索会跳过。")

    questions_text = st.text_area(
        "请输入问题，每行一个，可批量搜索",
        height=160,
        placeholder="例如：\n商业银行信息科技风险管理有哪些评估要求？\n数据中心监管指引对灾备有什么要求？",
    )

    if st.button("开始检索并回答", type="primary"):
        questions = parse_questions(questions_text)
        if not questions:
            st.warning("请至少输入一个问题。")
            return

        for question in questions:
            st.divider()
            st.subheader(question)

            try:
                with st.status("正在检索知识库和外部资料...", expanded=False):
                    knowledge_docs, web_results, warnings, search_plan = run_search_pipeline(
                        question=question,
                        db_dir=db_dir,
                        top_k=top_k,
                        search_type=search_type,
                        use_web=use_web,
                        web_results_count=web_results_count,
                        use_multi_hop=use_multi_hop,
                        max_hops=max_hops if use_multi_hop else 0,
                        follow_up_count=follow_up_count,
                    )

                for warning in warnings:
                    st.warning(warning)

                with st.status("正在生成回答...", expanded=False):
                    answer = answer_question(question, knowledge_docs, web_results)

                st.markdown(answer)
                render_search_plan(search_plan)
                render_sources(knowledge_docs, web_results)
            except Exception as exc:
                st.error(f"处理失败：{exc}")


if __name__ == "__main__":
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
    except Exception:
        get_script_run_ctx = None

    if get_script_run_ctx is not None and get_script_run_ctx(suppress_warning=True) is None:
        command = [sys.executable, "-m", "streamlit", "run", str(Path(__file__).resolve()), *sys.argv[1:]]
        raise SystemExit(subprocess.call(command))

    main()
