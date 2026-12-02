"""Công cụ tra cứu giúp học viên tự viết benchmark (không gọi model, không sinh câu hỏi).

  python -m src.lookup --article 25          # in mọi chunk của Điều 25 kèm id, trang
  python -m src.lookup --grep "thử việc"     # tìm chuỗi nguyên văn trong chunk
  python -m src.lookup --id B-blld2019-p010-003

Dùng để chép đúng `page` và `evidence` (nguyên văn trong một chunk) vào benchmark/questions.json.
Nên đối chiếu thêm với PDF gốc vì text là OCR.
"""
from __future__ import annotations

import argparse
import sys

from src.retrievers import load_chunks
from src.run_bench import norm


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--article", type=int)
    g.add_argument("--grep")
    g.add_argument("--id")
    args = ap.parse_args()
    chunks = load_chunks()
    if args.article is not None:
        hits = [c for c in chunks if c["metadata"].get("article") == args.article]
    elif args.grep:
        hits = [c for c in chunks if norm(args.grep) in norm(c["text"])]
    else:
        hits = [c for c in chunks if c["id"] == args.id]
    for c in hits:
        m = c["metadata"]
        print(f"=== {c['id']} | trang {c['page']} | Chương {m.get('chapter')} | Điều {m.get('article')}. {m.get('article_title', '')}")
        print(c["text"], "\n")
    print(f"({len(hits)} chunk)")


if __name__ == "__main__":
    main()
