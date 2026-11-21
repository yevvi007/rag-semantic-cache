#!/usr/bin/env python3
import argparse
import json
import os
import re
import sys
from datasets import load_dataset

def parse_arguments():
    parser = argparse.ArgumentParser(
        description="High-Precision Regex Fetcher with Diversity Constraints."
    )

    # 1. Dataset Parameters
    parser.add_argument(
        "--dataset", type=str, default="wikimedia/wikipedia", help="Target repo."
    )
    parser.add_argument(
        "--config", type=str, default="20231101.en", help="Sub-configuration version."
    )
    parser.add_argument(
        "--split", type=str, default="train", help="Target dataset split."
    )

    # 2. Advanced High-Precision Filters
    parser.add_argument(
        "--keywords",
        type=str,
        default="apollo orbit rocket nasa planet astronomy moon shuttle satellite telescope mars",
        help="Space-separated token keywords used for exact word evaluation.",
    )
    parser.add_argument(
        "--min-unique-keywords",
        type=int,
        default=3,
        help="Minimum number of DIFFERENT keywords from the list that MUST appear in the text.",
    )
    parser.add_argument(
        "--min-total-hits",
        type=int,
        default=6,
        help="Minimum total combined whole-word keyword occurrences across the article.",
    )
    parser.add_argument(
        "--limit", type=int, default=40, help="Maximum files to save."
    )

    # 3. Output Parameters
    parser.add_argument(
        "--out-dir",
        type=str,
        default="data/sample-docs",
        help="Target folder path.",
    )

    return parser.parse_args()


def main():
    args = parse_arguments()

    # Split keywords and compile strict word-boundary regex patterns
    raw_keywords = [word.lower().strip() for word in args.keywords.split() if word.strip()]
    regex_pattern = re.compile(r"\b(" + "|".join(raw_keywords) + r")\b", re.IGNORECASE)

    os.makedirs(args.out_dir, exist_ok=True)

    print("📊 Precision Filtering Configuration:")
    print(f"  ↳ Must contain at least: {args.min_unique_keywords} DIFFERENT keywords")
    print(f"  ↳ Must have at least:    {args.min_total_hits} total keyword hits")
    print(f"  ↳ Target Cap:            {args.limit} files\n")

    print(f"📥 Streaming secure parquet blocks directly from Hugging Face...")
    try:
        raw_stream = load_dataset(args.dataset, args.config, split=args.split, streaming=True)
    except Exception as e:
        print(f"❌ Connection Error: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"💾 Scanning stream and shifting across alphabetical rows...")
    collected_count = 0
    checked_rows = 0
    skipped_interval_counter = 0

    for item in raw_stream:
        checked_rows += 1
        
        # DIVERSITY STRATEGY: Skip 80% of rows dynamically to break past the 'A' section
        # This forces the stream reader to sample deeper alphabetical sections of Wikipedia
        if collected_count < (args.limit // 2):
            skipped_interval_counter += 1
            if skipped_interval_counter % 5 != 0:
                continue

        title = str(item.get("title", "")).strip()
        text = str(item.get("text", "")).strip()

        if not text or not title:
            continue

        text_lower = text.lower()

        # 1. Track ALL whole-word occurrences
        all_body_matches = regex_pattern.findall(text_lower)
        total_hits = len(all_body_matches)

        # 2. Track UNIQUE keyword occurrence diversity
        # Converted to a set to see how many individual target terms matched
        unique_matches_found = set(all_body_matches)
        unique_count = len(unique_matches_found)

        # Strict Multi-Gate Rule: Must hit total density AND keyword variety thresholds
        if unique_count >= args.min_unique_keywords and total_hits >= args.min_total_hits:
            
            safe_title = "".join([c if c.isalnum() else "_" for c in title]).strip("_")
            file_path = os.path.join(args.out_dir, f"{safe_title[:60]}.json")

            with open(file_path, "w", encoding="utf-8") as f:
                json.dump({"title": title, "text": text}, f, ensure_ascii=False, indent=2)

            collected_count += 1
            print(f"  [+] Target Saved ({collected_count}/{args.limit}): \"{title[:25]}\" | Unique: {unique_count} | Total Hits: {total_hits}")

            if collected_count >= args.limit:
                print(f"\n✅ Operations complete. Saved {collected_count} highly targeted JSON documents.")
                # Force an immediate, clean system-level process termination.
                # This prevents the background C++ PyArrow garbage threads from crashing on exit.
                sys.stdout.flush()
                os._exit(0)
                
        if checked_rows % 10000 == 0:
            print(f"  ⏳ Checked {checked_rows} rows. Broadening search markers...")

    print(f"\n✅ Complete. Saved {collected_count} high-relevance documents.")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
