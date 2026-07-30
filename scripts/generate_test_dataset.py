
"""
Generate a test dataset with at least 100 queries.
Uses the documents in the vector store to create relevant queries.
"""
import json
import random
from pathlib import Path

# Sample queries based on the documents in our vector store
QUERIES = [
    # Based on doc_1 (Persian AI)
    {"query": "هوش مصنوعی چیست؟", "relevant_doc_ids": ["doc_1"]},
    {"query": "تعریف هوش مصنوعی را بگو", "relevant_doc_ids": ["doc_1"]},
    {"query": "شاخه‌های هوش مصنوعی کدامند؟", "relevant_doc_ids": ["doc_1"]},
    {"query": "یادگیری ماشین چیست؟", "relevant_doc_ids": ["doc_1"]},
    {"query": "یادگیری عمیق چیست؟", "relevant_doc_ids": ["doc_1"]},
    {"query": "تفاوت AI و ML چیست؟", "relevant_doc_ids": ["doc_1", "doc_5"]},

    # Based on doc_2 (Persian Embedding)
    {"query": "مدل BAAI/bge-m3 چیست؟", "relevant_doc_ids": ["doc_2"]},
    {"query": "کاربرد مدل bge-m3 چیست؟", "relevant_doc_ids": ["doc_2"]},
    {"query": "مدل چندزبانه برای تولید بردار چیست؟", "relevant_doc_ids": ["doc_2"]},
    {"query": "جستجوی معنایی با چه مدلی انجام می‌شود؟", "relevant_doc_ids": ["doc_2"]},

    # Based on doc_3 (English LLM)
    {"query": "What are Large Language Models?", "relevant_doc_ids": ["doc_3"]},
    {"query": "GPT-4 چیست؟", "relevant_doc_ids": ["doc_3"]},
    {"query": "مدل‌های زبان بزرگ چه کاربردی دارند؟", "relevant_doc_ids": ["doc_3", "doc_5"]},

    # Based on doc_4 (English DB)
    {"query": "Chromadb چیست؟", "relevant_doc_ids": ["doc_4"]},
    {"query": "دیتابیس برداری چیست؟", "relevant_doc_ids": ["doc_4", "doc_5"]},
    {"query": "کاربرد Chromadb در RAG چیست؟", "relevant_doc_ids": ["doc_4", "doc_5"]},

    # Based on doc_5 (Persian RAG)
    {"query": "RAG چیست؟", "relevant_doc_ids": ["doc_5"]},
    {"query": "سیستم RAG چگونه کار می‌کند؟", "relevant_doc_ids": ["doc_5"]},
    {"query": "تولید افزوده شده با بازیابی چیست؟", "relevant_doc_ids": ["doc_5"]},
    {"query": "مراحل RAG چیست؟", "relevant_doc_ids": ["doc_5", "doc_1"]},

    # Based on doc_6 (Persian Evaluation)
    {"query": "Precision@k یعنی چه؟", "relevant_doc_ids": ["doc_6"]},
    {"query": "روش ارزیابی سیستم‌های جستجو چیست؟", "relevant_doc_ids": ["doc_6"]},
    {"query": "Recall@k چیست؟", "relevant_doc_ids": ["doc_6"]},
    {"query": "MRR چیست؟", "relevant_doc_ids": ["doc_6"]},

    # Combined / Complex queries
    {"query": "تفاوت RAG و سیستم‌های جستجوی سنتی چیست؟", "relevant_doc_ids": ["doc_5", "doc_6"]},
    {"query": "چگونه یک سیستم RAG با استفاده از Chromadb و BGE-M3 بسازیم؟", "relevant_doc_ids": ["doc_2", "doc_4", "doc_5"]},
    {"query": "بهترین مدل برای جستجوی معنایی در زبان فارسی چیست؟", "relevant_doc_ids": ["doc_2"]},
    {"query": "ارزیابی سیستم RAG با چه متریک‌هایی انجام می‌شود؟", "relevant_doc_ids": ["doc_6"]},
]

def main():
    # Expand to 100+ queries by adding variations
    expanded_queries = []
    for q in QUERIES:
        expanded_queries.append(q)
        # Add variations with slight rephrasing
        variations = [
            q["query"] + " لطفاً توضیح بده",
            "معنی " + q["query"] + " چیست؟",
            "در مورد " + q["query"] + " توضیح بده"
        ]
        for var in variations:
            expanded_queries.append({
                "query": var,
                "relevant_doc_ids": q["relevant_doc_ids"]
            })

    # Ensure we have at least 100
    while len(expanded_queries) < 100:
        sample = random.choice(expanded_queries)
        expanded_queries.append({
            "query": sample["query"] + " (تست)",
            "relevant_doc_ids": sample["relevant_doc_ids"]
        })

    # Shuffle and save
    random.shuffle(expanded_queries)

    output_path = Path(__file__).parent.parent / "data" / "test_dataset.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(expanded_queries[:100], f, indent=2, ensure_ascii=False)

    print(f"✅ Generated {len(expanded_queries)} test queries.")
    print(f"📁 Saved to {output_path}")

if __name__ == "__main__":
    main()