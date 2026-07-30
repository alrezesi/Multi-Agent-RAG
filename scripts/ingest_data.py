import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from src.core.vector_store import VectorStoreManager

SAMPLE_DOCS = [
    {
        "id": "doc_1",
        "text": "هوش مصنوعی (AI) شاخه‌ای از علوم رایانه است که به ساخت ماشین‌های هوشمند می‌پردازد. یادگیری ماشین و یادگیری عمیق زیرمجموعه‌های آن هستند.",
        "metadata": {"source": "persian_ai", "category": "technology"}
    },
    {
        "id": "doc_2",
        "text": "مدل BAAI/bge-m3 یک مدل چندزبانه برای تولید بردارهای متنی است که عملکرد بسیار خوبی در زبان فارسی و جستجوی معنایی دارد.",
        "metadata": {"source": "persian_embedding", "category": "nlp"}
    },
    {
        "id": "doc_3",
        "text": "Large Language Models (LLMs) like GPT-4 and Claude are trained on massive text datasets to generate human-like text and perform complex reasoning tasks.",
        "metadata": {"source": "english_llm", "category": "ai"}
    },
    {
        "id": "doc_4",
        "text": "Chromadb is an open-source vector database designed for storing and querying embeddings. It is lightweight and perfect for local development.",
        "metadata": {"source": "english_db", "category": "database"}
    },
    {
        "id": "doc_5",
        "text": "در سیستم RAG (تولید افزوده شده با بازیابی)، ابتدا اسناد مرتبط از دیتابیس برداری پیدا می‌شوند، سپس به مدل زبان بزرگ داده می‌شوند تا پاسخ دقیق‌تری تولید کنند.",
        "metadata": {"source": "persian_rag", "category": "system"}
    },
    {
        "id": "doc_6",
        "text": "روش ارزیابی Precision@k یعنی چه نسبتی از k سند بازیابی‌شده، واقعاً مرتبط هستند. این متریک در ارزیابی سیستم‌های جستجو بسیار مهم است.",
        "metadata": {"source": "persian_eval", "category": "evaluation"}
    }
]


def main():
    print("🚀 Initializing Vector Store in PERSISTENT mode...")

    # از حالت پایدار استفاده کن (reset_db=False)
    vector_store = VectorStoreManager(
        persist_directory="./data/chroma_db",
        reset_db=False  # <-- دیتابیس را پاک نمی‌کند
    )

    # اگر دیتابیس از قبل پر شده بود، از اضافه کردن مجدد جلوگیری کن
    if vector_store.count() > 0:
        print(f"⚠️ Vector store already has {vector_store.count()} documents. Skipping ingestion.")
        print(f"📁 Database path: {vector_store.persist_directory}")
        return

    # در غیر این صورت، اسناد را اضافه کن
    vector_store.add_documents(SAMPLE_DOCS)

    print(f"✅ Successfully ingested {len(SAMPLE_DOCS)} documents.")
    print(f"📊 Total documents in DB: {vector_store.count()}")
    print(f"📁 Database path: {vector_store.persist_directory}")


if __name__ == "__main__":
    main()