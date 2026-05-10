import os
import shutil
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

load_dotenv()

DOCS_DIR = "docs"
DB_DIR = "db"


def get_embeddings():
    api_key = os.getenv("SILICONFLOW_API_KEY")
    if not api_key:
        raise ValueError("没有找到 SILICONFLOW_API_KEY，请检查 .env 文件。")

    return OpenAIEmbeddings(
        model="BAAI/bge-m3",
        api_key=api_key,
        base_url="https://api.siliconflow.cn/v1"
    )


def load_documents():
    docs = []
    docs_path = Path(DOCS_DIR)

    if not docs_path.exists():
        docs_path.mkdir(parents=True, exist_ok=True)
        raise FileNotFoundError("已创建 docs 文件夹，请把 PDF、Word、txt、md 文件放进去后再运行。")

    for file in docs_path.rglob("*"):
        if file.is_dir():
            continue

        suffix = file.suffix.lower()

        try:
            if suffix == ".pdf":
                loader = PyPDFLoader(str(file))
                docs.extend(loader.load())

            elif suffix in [".txt", ".md"]:
                loader = TextLoader(str(file), encoding="utf-8")
                docs.extend(loader.load())

            elif suffix == ".docx":
                loader = Docx2txtLoader(str(file))
                docs.extend(loader.load())

            else:
                print(f"跳过不支持的文件：{file}")

        except Exception as e:
            print(f"读取失败：{file}，原因：{e}")

    return docs


def main():
    print("开始加载法规/制度文档...")
    docs = load_documents()

    if not docs:
        raise ValueError("没有加载到任何文档，请检查 docs 文件夹是否有文件。")

    print(f"原始文档页/段数量：{len(docs)}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
        separators=["\n\n", "\n", "。", "；", "，", " ", ""]
    )

    chunks = splitter.split_documents(docs)
    print(f"切分后的 chunk 数量：{len(chunks)}")

    if os.path.exists(DB_DIR):
        shutil.rmtree(DB_DIR)
        print("已删除旧向量库，准备重建。")

    embeddings = get_embeddings()

    BATCH_SIZE = 32

    vectorstore = None

    for i in range(0, len(chunks), BATCH_SIZE):

        batch = chunks[i:i + BATCH_SIZE]

        print(f"正在处理 batch {i // BATCH_SIZE + 1}")

        if vectorstore is None:

            vectorstore = Chroma.from_documents(
                documents=batch,
                embedding=embeddings,
                persist_directory=DB_DIR
        )

        else:

            vectorstore.add_documents(batch)

    print("法规 RAG 知识库入库完成！")


if __name__ == "__main__":
    main()