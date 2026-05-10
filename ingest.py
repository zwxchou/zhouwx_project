import argparse
import json
import os
import re
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

DEFAULT_DOCS_DIR = "docs"
DEFAULT_DB_DIR = "db"
SUPPORTED_SUFFIXES = {".pdf", ".txt", ".md", ".docx"}

ARTICLE_PATTERN = re.compile(
    r"(?m)(?=^\s*第[一二三四五六七八九十百千万零〇两\d]+条(?:\s|　|$|[，,。：:、]))"
)
ARTICLE_TITLE_PATTERN = re.compile(r"^\s*(第[一二三四五六七八九十百千万零〇两\d]+条)")
INLINE_ARTICLE_PATTERN = re.compile(
    r"([。；;])\s*(第[一二三四五六七八九十百千万零〇两\d]+条(?:\s|　|[，,。：:、]))"
)


def get_required_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise ValueError(f"缺少环境变量 {name}，请在 .env 文件中配置。")
    return value


def get_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3"),
        api_key=get_required_env("SILICONFLOW_API_KEY"),
        base_url=os.getenv("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1"),
    )


def iter_source_files(docs_dir: Path):
    return sorted(
        (path for path in docs_dir.rglob("*") if path.is_file()),
        key=lambda path: str(path).lower(),
    )


def build_loader(file_path: Path):
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        return PyPDFLoader(str(file_path))
    if suffix in {".txt", ".md"}:
        return TextLoader(str(file_path), encoding="utf-8", autodetect_encoding=True)
    if suffix == ".docx":
        return Docx2txtLoader(str(file_path))
    return None


def text_size(documents: list[Document]) -> int:
    return sum(len(doc.page_content.strip()) for doc in documents)


def load_pdf_text(file_path: Path) -> list[Document]:
    loader = PyPDFLoader(str(file_path))
    documents = loader.load()
    for doc in documents:
        doc.metadata["source"] = str(file_path)
        doc.metadata["ocr"] = False
    return documents


def collect_texts_from_value(value) -> list[str]:
    texts = []
    if isinstance(value, str):
        stripped = value.strip()
        if stripped:
            texts.append(stripped)
    elif isinstance(value, list):
        for item in value:
            texts.extend(collect_texts_from_value(item))
    return texts


def collect_ocr_texts(data) -> list[str]:
    if isinstance(data, dict):
        texts = []
        for key in ("rec_texts", "texts", "text", "transcription"):
            if key in data:
                texts.extend(collect_texts_from_value(data[key]))
        if texts:
            return texts

        for value in data.values():
            texts.extend(collect_ocr_texts(value))
        return texts

    if isinstance(data, list):
        texts = []
        for item in data:
            texts.extend(collect_ocr_texts(item))
        return texts

    return []


def paddle_result_to_data(result):
    if isinstance(result, dict):
        return result
    if hasattr(result, "json"):
        value = result.json
        if callable(value):
            value = value()
        return value
    if hasattr(result, "to_dict"):
        return result.to_dict()
    return None


def extract_text_from_paddle_result(result) -> str:
    data = paddle_result_to_data(result)
    texts = collect_ocr_texts(data) if data is not None else []
    if texts:
        return "\n".join(texts)

    if hasattr(result, "save_to_json"):
        with tempfile.TemporaryDirectory() as temp_dir:
            result.save_to_json(save_path=temp_dir)
            json_files = sorted(Path(temp_dir).glob("*.json"))
            all_texts = []
            for json_file in json_files:
                with json_file.open("r", encoding="utf-8") as file:
                    all_texts.extend(collect_ocr_texts(json.load(file)))
            if all_texts:
                return "\n".join(all_texts)

    return ""


def load_pdf_ocr(
    file_path: Path,
    lang: str,
    device: str | None,
    det_model: str | None,
    rec_model: str | None,
) -> list[Document]:
    try:
        from paddleocr import PaddleOCR
    except ImportError as exc:
        raise RuntimeError(
            "需要安装 PaddleOCR 依赖后才能处理扫描版 PDF：pip install paddlepaddle paddleocr"
        ) from exc

    documents = []
    kwargs = {
        "lang": lang,
        "use_doc_orientation_classify": True,
        "use_doc_unwarping": True,
        "use_textline_orientation": True,
    }
    if device:
        kwargs["device"] = device
    if det_model:
        kwargs["text_detection_model_name"] = det_model
    if rec_model:
        kwargs["text_recognition_model_name"] = rec_model

    ocr = PaddleOCR(**kwargs)
    results = ocr.predict(input=str(file_path))
    for page_index, result in enumerate(results):
        text = extract_text_from_paddle_result(result)
        documents.append(
            Document(
                page_content=text,
                metadata={
                    "source": str(file_path),
                    "page": page_index,
                    "ocr": True,
                    "ocr_engine": "paddleocr",
                    "ocr_lang": lang,
                    "ocr_device": device or "auto",
                    "ocr_det_model": det_model or "default",
                    "ocr_rec_model": rec_model or "default",
                },
            )
        )
    return documents


def load_pdf(
    file_path: Path,
    ocr_mode: str,
    min_text_chars: int,
    ocr_lang: str,
    ocr_device: str | None,
    ocr_det_model: str | None,
    ocr_rec_model: str | None,
):
    text_documents = []
    if ocr_mode != "always":
        text_documents = load_pdf_text(file_path)

    should_ocr = ocr_mode == "always" or (
        ocr_mode == "auto" and text_size(text_documents) < min_text_chars
    )
    if not should_ocr:
        return text_documents, "text"

    ocr_documents = load_pdf_ocr(
        file_path=file_path,
        lang=ocr_lang,
        device=ocr_device,
        det_model=ocr_det_model,
        rec_model=ocr_rec_model,
    )
    if text_size(ocr_documents) == 0 and text_documents:
        print(f"OCR 未提取到文字，保留普通文本提取结果：{file_path}")
        return text_documents, "text"
    return ocr_documents, "ocr"


def load_non_pdf(file_path: Path) -> list[Document]:
    loader = build_loader(file_path)
    documents = loader.load()
    for doc in documents:
        doc.metadata["source"] = str(file_path)
    return documents


def normalize_article_headings(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return INLINE_ARTICLE_PATTERN.sub(r"\1\n\2", text)


def split_doc_by_articles(doc: Document) -> list[Document]:
    text = normalize_article_headings(doc.page_content)
    parts = [part.strip() for part in ARTICLE_PATTERN.split(text) if part.strip()]

    article_docs = []
    for part in parts:
        metadata = dict(doc.metadata)
        match = ARTICLE_TITLE_PATTERN.match(part)
        if match:
            metadata["article"] = match.group(1)
            metadata["split_level"] = "article"
        else:
            metadata["split_level"] = "section"
        article_docs.append(Document(page_content=part, metadata=metadata))

    return article_docs or [doc]


def load_documents(docs_dir: Path, args):
    if not docs_dir.exists():
        docs_dir.mkdir(parents=True, exist_ok=True)
        raise FileNotFoundError(f"已创建 {docs_dir} 目录，请放入 PDF、Word、TXT 或 Markdown 文档后再运行。")

    documents = []
    skipped = Counter()
    failed = []
    load_methods = Counter()

    for file_path in iter_source_files(docs_dir):
        suffix = file_path.suffix.lower()
        if suffix not in SUPPORTED_SUFFIXES:
            skipped[suffix or "(无扩展名)"] += 1
            continue

        try:
            if suffix == ".pdf":
                loaded, method = load_pdf(
                    file_path=file_path,
                    ocr_mode=args.ocr,
                    min_text_chars=args.min_pdf_text_chars,
                    ocr_lang=args.ocr_lang,
                    ocr_device=args.ocr_device,
                    ocr_det_model=args.ocr_det_model,
                    ocr_rec_model=args.ocr_rec_model,
                )
                load_methods[f"pdf_{method}"] += 1
            else:
                loaded = load_non_pdf(file_path)
                load_methods[suffix.lstrip(".")] += 1

            documents.extend(loaded)
            print(f"已加载：{file_path} ({len(loaded)} 页/段)")
        except Exception as exc:
            failed.append((file_path, exc))
            print(f"加载失败：{file_path}，原因：{exc}")

    return documents, skipped, failed, load_methods


def split_documents(documents, chunk_size: int, chunk_overlap: int):
    article_docs = []
    article_count = 0

    for doc in documents:
        split_docs = split_doc_by_articles(doc)
        for split_doc in split_docs:
            if split_doc.metadata.get("split_level") == "article":
                article_count += 1
            article_docs.append(split_doc)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", "；", "，", "、", " ", ""],
    )

    chunks = []
    for doc in article_docs:
        if len(doc.page_content) <= chunk_size:
            doc.metadata["chunk_in_article"] = 1
            doc.metadata["chunk_count_in_article"] = 1
            chunks.append(doc)
            continue

        sub_chunks = splitter.split_documents([doc])
        total = len(sub_chunks)
        for index, chunk in enumerate(sub_chunks, 1):
            chunk.metadata["chunk_in_article"] = index
            chunk.metadata["chunk_count_in_article"] = total
            chunks.append(chunk)

    return chunks, article_count, len(article_docs)


def recreate_db(db_dir: Path) -> None:
    if db_dir.exists():
        shutil.rmtree(db_dir)
        print(f"已删除旧向量库：{db_dir}")
    db_dir.mkdir(parents=True, exist_ok=True)


def write_vectorstore(chunks, db_dir: Path, batch_size: int) -> None:
    embeddings = get_embeddings()
    vectorstore = None
    total_batches = (len(chunks) + batch_size - 1) // batch_size

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        batch_no = start // batch_size + 1
        print(f"写入向量库：batch {batch_no}/{total_batches}，片段 {len(batch)}")

        if vectorstore is None:
            vectorstore = Chroma.from_documents(
                documents=batch,
                embedding=embeddings,
                persist_directory=str(db_dir),
            )
        else:
            vectorstore.add_documents(batch)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="构建法规 RAG 向量库")
    parser.add_argument("--docs-dir", default=DEFAULT_DOCS_DIR, help="原始文档目录")
    parser.add_argument("--db-dir", default=DEFAULT_DB_DIR, help="向量数据库目录")
    parser.add_argument("--chunk-size", type=int, default=800, help="文本切片长度")
    parser.add_argument("--chunk-overlap", type=int, default=150, help="文本切片重叠长度")
    parser.add_argument("--batch-size", type=int, default=32, help="向量写入批量大小")
    parser.add_argument(
        "--ocr",
        choices=["auto", "always", "off"],
        default="auto",
        help="PDF OCR 模式。auto 会在普通文本过少时自动 OCR。",
    )
    parser.add_argument("--min-pdf-text-chars", type=int, default=80, help="低于该字符数的 PDF 视为扫描件")
    parser.add_argument("--ocr-lang", default="ch", help="PaddleOCR 语言，中文文档建议 ch")
    parser.add_argument("--ocr-device", default=None, help="PaddleOCR 推理设备，例如 cpu、gpu:0；默认自动选择")
    parser.add_argument(
        "--ocr-det-model",
        default=None,
        help="PaddleOCR 文本检测模型，例如 PP-OCRv5_server_det 或 PP-OCRv5_mobile_det",
    )
    parser.add_argument(
        "--ocr-rec-model",
        default=None,
        help="PaddleOCR 文本识别模型，例如 PP-OCRv5_server_rec 或 PP-OCRv5_mobile_rec",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    docs_dir = Path(args.docs_dir)
    db_dir = Path(args.db_dir)

    if args.chunk_overlap >= args.chunk_size:
        raise ValueError("--chunk-overlap 必须小于 --chunk-size")
    if args.batch_size <= 0:
        raise ValueError("--batch-size 必须大于 0")
    if args.min_pdf_text_chars < 0:
        raise ValueError("--min-pdf-text-chars 不能小于 0")

    print(f"开始加载文档：{docs_dir}")
    documents, skipped, failed, load_methods = load_documents(docs_dir, args)
    if not documents:
        raise ValueError(f"没有成功加载任何文档，请检查 {docs_dir} 目录中的文件格式和内容。")

    print(f"成功加载原始页/段：{len(documents)}")
    if load_methods:
        methods_text = ", ".join(f"{name}: {count}" for name, count in sorted(load_methods.items()))
        print(f"加载方式统计：{methods_text}")
    if skipped:
        skipped_text = ", ".join(f"{suffix}: {count}" for suffix, count in sorted(skipped.items()))
        print(f"已跳过不支持的文件：{skipped_text}")
    if failed:
        print(f"加载失败文件数：{len(failed)}，已继续处理其他文件。")

    chunks, article_count, block_count = split_documents(documents, args.chunk_size, args.chunk_overlap)
    if not chunks:
        raise ValueError("文档已加载，但切片结果为空，请检查文档是否可提取文本。")

    print(f"条文预切分完成：识别 {article_count} 个条文块，共 {block_count} 个一级块")
    print(f"二次切片完成：{len(chunks)} 个 chunk")
    recreate_db(db_dir)
    write_vectorstore(chunks, db_dir, args.batch_size)
    print(f"向量库构建完成：{db_dir}")


if __name__ == "__main__":
    main()
