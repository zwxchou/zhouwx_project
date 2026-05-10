import os
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

DB_DIR = "db"


SYSTEM_PROMPT = """
你是一个严谨的法规制度问答助手。

你必须遵守以下规则：

1. 只能基于【检索到的法规/制度上下文】回答。
2. 如果上下文中没有明确依据，必须回答：
   “未在当前知识库中找到明确依据。”
3. 不得编造法规名称、制度名称、条款编号、金额、期限、责任主体。
4. 回答要结构化，优先使用：
   - 结论
   - 依据
   - 风险提示
   - 建议
5. 如果上下文中有原文依据，要尽量引用原文关键句。
6. 如果不同文件之间存在冲突，要提示“不同文件规定可能存在差异”。

【检索到的法规/制度上下文】
{context}
"""


def get_embeddings():
    api_key = os.getenv("SILICONFLOW_API_KEY")
    if not api_key:
        raise ValueError("没有找到 SILICONFLOW_API_KEY，请检查 .env 文件。")

    return OpenAIEmbeddings(
        model="BAAI/bge-m3",
        api_key=api_key,
        base_url="https://api.siliconflow.cn/v1"
    )


def get_llm():
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise ValueError("没有找到 DEEPSEEK_API_KEY，请检查 .env 文件。")

    return ChatOpenAI(
        model="deepseek-chat",
        api_key=api_key,
        base_url="https://api.deepseek.com",
        temperature=0
    )


def format_docs(docs):
    text_list = []

    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "未知文件")
        page = doc.metadata.get("page", None)

        if page is not None:
            source_info = f"来源：{source}，第 {page + 1} 页"
        else:
            source_info = f"来源：{source}"

        text = f"""
【资料{i}】
{source_info}
内容：
{doc.page_content}
"""
        text_list.append(text)

    return "\n\n".join(text_list)


def main():
    if not os.path.exists(DB_DIR):
        raise FileNotFoundError("没有找到 db 向量库，请先运行：python ingest.py")

    embeddings = get_embeddings()

    vectorstore = Chroma(
        persist_directory=DB_DIR,
        embedding_function=embeddings
    )

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 6}
    )

    llm = get_llm()

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{question}")
    ])

    print("法规 RAG 问答系统已启动。输入 q 退出。")

    while True:
        question = input("\n请输入你的问题：").strip()

        if question.lower() in ["q", "quit", "exit"]:
            print("已退出。")
            break

        if not question:
            continue

        docs = retriever.invoke(question)

        context = format_docs(docs)

        messages = prompt.invoke({
            "context": context,
            "question": question
        })

        response = llm.invoke(messages)

        print("\n========== AI 回答 ==========")
        print(response.content)

        print("\n========== 检索来源 ==========")
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get("source", "未知文件")
            page = doc.metadata.get("page", None)

            if page is not None:
                print(f"{i}. {source}，第 {page + 1} 页")
            else:
                print(f"{i}. {source}")

            preview = doc.page_content[:120].replace("\n", " ")
            print(f"   片段：{preview}...")


if __name__ == "__main__":
    main()