"""Chạy benchmark một cấu hình trên một split.

  python -m src.run_bench --config dense_k3 --split dev            # retrieval + agent
  python -m src.run_bench --config dense_k3 --split dev --no-agent # chỉ retrieval (không tốn API)

Đọc benchmark/questions.json (do học viên viết, schema data/README.md của đề). Gold CHỈ dùng
để chấm sau khi chạy, không đưa vào retriever hay agent. Câu hỏi được truyền nguyên văn; filter
chỉ lấy từ trường `filter` mà người dùng cung cấp trước (nếu có) hoặc do agent tự suy ra (ghi trace).

Định nghĩa hit (giống starter/baseline.py): chunk cùng source_id, cùng page và chứa nguyên văn
evidence (so khớp sau khi chuẩn hóa khoảng trắng, chữ thường, NFC). Các phần tử gold là evidence
thay thế: khớp một phần tử là đủ.

Đầu ra: results/<split>/<config>/{retrieval.json, traces.json, summary.json}
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", s or "").lower()).strip()


def is_hit(chunk: dict, gold: list[dict]) -> bool:
    text = norm(chunk["text"])
    return any(chunk["source_id"] == g["source_id"] and int(chunk["page"]) == int(g["page"])
               and norm(g["evidence"]) in text for g in gold)


def first_hit_rank(results: list[dict], gold: list[dict]) -> int | None:
    for r in results:
        if is_hit(r, gold):
            return r["rank"]
    return None


def load_questions(path: Path, split: str) -> list[dict]:
    qs = [q for q in json.loads(path.read_text(encoding="utf-8")) if q["split"] == split]
    ids = [q["id"] for q in qs]
    if len(set(ids)) != len(ids):
        raise ValueError("id câu hỏi bị trùng")
    return qs


def answerable(q: dict) -> bool:
    return q.get("answerable", True) is not False


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", required=True, choices=["dev", "test"])
    ap.add_argument("--questions", type=Path, default=ROOT / "benchmark/questions.json")
    ap.add_argument("--configs", type=Path, default=ROOT / "configs/configs.json")
    ap.add_argument("--no-agent", action="store_true")
    args = ap.parse_args()

    from dotenv import load_dotenv
    from src.retrievers import build

    load_dotenv(ROOT / ".env")
    cfg = json.loads(args.configs.read_text(encoding="utf-8"))["configs"][args.config]
    qs = load_questions(args.questions, args.split)
    retr = build(cfg["method"], **cfg.get("params", {}))
    out_dir = ROOT / "results" / args.split / args.config
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Retrieval-only trên câu hỏi gốc, luôn xuất top-3 để so sánh cùng cutoff.
    rows, t0 = [], time.perf_counter()
    for q in qs:
        user_filter = q.get("filter") if cfg.get("use_user_filter") else None
        ts = time.perf_counter()
        res = retr.search(q["question"], filters=user_filter, top_k=max(3, cfg.get("top_k", 3)))
        row = {"query_id": q["id"], "question": q["question"], "filter": user_filter,
               "answerable": answerable(q), "seconds": round(time.perf_counter() - ts, 4),
               "top3": [{"id": r["id"], "rank": r["rank"], "score": r["score"], "page": r["page"],
                         "article": r["metadata"].get("article")} for r in res[:3]]}
        if answerable(q):
            row["first_hit_rank"] = first_hit_rank(res[:3], q["gold"])
        rows.append(row)
    retr_seconds = time.perf_counter() - t0
    ans = [r for r in rows if r["answerable"]]
    n = len(ans)
    summary = {"config": args.config, "split": args.split, "method": retr.name, "params": cfg,
               "questions": len(qs), "answerable": n, "unanswerable": len(qs) - n,
               "retrieval": {"hit@1": f"{sum(r['first_hit_rank'] == 1 for r in ans)}/{n}",
                             "evidence_hit@3": f"{sum(r['first_hit_rank'] is not None for r in ans)}/{n}",
                             "mrr@3": round(sum(1 / r["first_hit_rank"] for r in ans if r["first_hit_rank"]) / n, 4) if n else None,
                             "seconds_total": round(retr_seconds, 3)}}
    (out_dir / "retrieval.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # 2) Agent thật.
    if not args.no_agent:
        from src.agent import OpenRouterClient, run_agent

        llm = OpenRouterClient(model=cfg.get("model"))
        traces = []
        for q in qs:
            tr = run_agent(q["question"], llm, retr, max_searches=cfg.get("max_searches", 3),
                           top_k=cfg.get("top_k", 3), budget=cfg.get("budget", 2400),
                           allow_filters=cfg.get("agent_filters", True))
            tr = {"query_id": q["id"], "question": q["question"], "answerable": answerable(q), **tr}
            if answerable(q):
                tr["context_has_evidence"] = any(is_hit(c, q["gold"]) for c in tr["context"])
            traces.append(tr)
            print(f"{q['id']}: {tr['status']} searches={tr['n_search']} {tr['seconds']}s", flush=True)
        (out_dir / "traces.json").write_text(json.dumps(traces, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        ok = [t for t in traces if t["status"] != "error"]
        ta = [t for t in traces if t["answerable"]]
        tu = [t for t in traces if not t["answerable"]]
        dist: dict[int, int] = {}
        for t in ok:
            dist[t["n_search"]] = dist.get(t["n_search"], 0) + 1
        summary["agent"] = {
            "model": llm.model,
            "errors": f"{len(traces) - len(ok)}/{len(traces)}",
            "tool_use": f"{sum(t['n_search'] > 0 for t in ok)}/{len(ok)}",
            "search_calls_distribution": dict(sorted(dist.items())),
            "context_evidence_rate": f"{sum(t.get('context_has_evidence', False) for t in ta)}/{len(ta)}",
            "answered_with_citation": f"{sum(t['status'] == 'answered' for t in ok)}/{len(ok)}",
            "abstain_on_unanswerable(auto, cần chấm tay)": f"{sum(t['status'] == 'abstain' for t in tu)}/{len(tu)}",
            "abstain_on_answerable": f"{sum(t['status'] == 'abstain' for t in ta)}/{len(ta)}",
            "seconds_total": round(sum(t["seconds"] for t in traces), 2),
            "prompt_tokens": sum(t["usage"]["prompt_tokens"] for t in traces),
            "completion_tokens": sum(t["usage"]["completion_tokens"] for t in traces),
            "cost_usd(OpenRouter usage)": round(sum(t["usage"]["cost"] for t in traces), 6),
            "note": "Grounded answer, citation hợp lệ và abstention phải CHẤM TAY (reviews.json)."}
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
