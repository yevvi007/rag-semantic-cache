#!/usr/bin/env python3
import argparse
import json
import os
import re
import sys
import numpy as np
from datasets import load_dataset
from sentence_transformers import SentenceTransformer

def parse_arguments():
    parser = argparse.ArgumentParser(
        description="High-Precision Hybrid Streaming Vector Fetcher."
    )
    parser.add_argument(
        "--keywords",
        type=str,
        default="apollo orbit rocket nasa planet astronomy moon shuttle satellite telescope mars space",
        help="Space-separated token keywords used for candidate pre-filtering.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=40,
        help="Maximum final top semantic files to save.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="data/sample-docs",
        help="Target folder path.",
    )
    return parser.parse_args()


def main():
    args = parse_arguments()
    os.makedirs(args.out_dir, exist_ok=True)

    # 1. Compile broad keywords to scan the global streaming timeline
    raw_keywords = [
        word.lower().strip() for word in args.keywords.split() if word.strip()
    ]
    regex_pattern = re.compile(
        r"\b(" + "|".join(raw_keywords) + r")\b", re.IGNORECASE
    )

    # 2. Initialize our CPU embedding model
    print(
        "🤖 Initializing Lightweight Local Embedding Engine (CPU Optimized)..."
    )
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    query_text = "NASA Apollo moon landings space rocket exploration astronomy telescope orbit mars"
    print(f"🎯 Semantic Target Query: '{query_text}'")
    query_vector = model.encode(query_text)

    # 3. Stream the dataset using low-RAM mode to gather candidates from across the alphabet
    print(
        "📥 Streaming global Wikipedia dataset to gather topic candidates..."
    )
    try:
        raw_stream = load_dataset(
            "wikimedia/wikipedia", "20220301.en", split="train", streaming=True
        )
    except Exception as e:
        print(f"❌ Connection Error: {e}", file=sys.stderr)
        sys.exit(1)

    candidate_articles = []
    # Gather a pool of 300 candidates to run the vector search on
    CANDIDATE_POOL_MAX = 300

    print(
        f"⏳ Scanning global records for the first {CANDIDATE_POOL_MAX} broad keyword matches..."
    )
    for item in raw_stream:
        title = str(item.get("title", "")).strip()
        text = str(item.get("text", "")).strip()

        if not text or not title:
            continue

        # If it mentions any of our space keywords, add it to our candidate pool
        if regex_pattern.search(title) or regex_pattern.search(text):
            candidate_articles.append({"title": title, "text": text})

            if len(candidate_articles) >= CANDIDATE_POOL_MAX:
                break

    print(
        f"✅ Found {len(candidate_articles)} broad candidates across different letters of the alphabet."
    )

    # 4. Convert our candidate pool into a local dataset for vector ranking
    print("🧠 Computing precise semantic vectors for candidates on your CPU...")
    # We embed the Title + the first 500 characters of the text for a strong semantic fingerprint
    fingerprints = [
        f"Title: {c['title']}. Content: {c['text'][:500]}"
        for c in candidate_articles
    ]
    candidate_vectors = model.encode(fingerprints, show_progress_bar=True)

    # 5. Run a manual Cosine/Dot Product similarity matrix check over our 300 candidates
    print("🔍 Ranking candidates using semantic similarity math...")
    # Dot product works perfectly here because SentenceTransformers outputs normalized vectors
    scores = np.dot(candidate_vectors, query_vector)

    # Sort candidates by their scores in descending order
    top_indices = np.argsort(scores)[::-1][: args.limit]

    print(f"檔案 Saving Top-{args.limit} closest matches to: {args.out_dir}")
    for rank, idx in enumerate(top_indices):
        match = candidate_articles[idx]
        title = match["title"]
        full_text = match["text"]
        score = float(scores[idx])

        # Generate a clean filename
        safe_title = "".join(
            [c if c.isalnum() else "_" for c in title]
        ).strip("_")
        file_path = os.path.join(
            args.out_dir, f"VectorMatch_{rank+1}_{safe_title[:40]}.json"
        )

        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(
                {"title": title, "text": full_text},
                f,
                ensure_ascii=False,
                indent=2,
            )

        print(
            f"  [+] Saved [{rank+1}/{args.limit}]: \"{title}\" (Similarity Score: {score:.4f})"
        )

    print("\n✅ Targeted full-text files are saved and ready for Java!")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
