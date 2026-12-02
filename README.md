# K5-L3B Day 7 — Agentic RAG trên Bộ luật Lao động 2019

Bài cá nhân của Đỗ Quang Vinh (2A202604122). Đề gốc: [DE_BAI.md](DE_BAI.md) · [GUIDE](GUIDE.md) · [BENCHMARK](BENCHMARK.md) · [RUBRIC](RUBRIC.md).

## Dữ liệu và index (tiếp nối Day 6)

| Mục | Giá trị |
|---|---|
| Corpus | Bộ luật Lao động 2019 (Bộ luật số 45/2019/QH14), PDF scan 83 trang, OCR Tesseract `vie` ở Day 6 |
| Chunk | Cấu hình B của Day 6: chunk theo cấu trúc Điều, tối đa 600 ký tự → **489 chunk** (`data/day6/chunks_B.jsonl`, copy từ repo Day06) |
| Embedding | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, 384 chiều, max 128 token (153/489 chunk bị cắt), chạy local CPU |
| Vector store | Chroma `PersistentClient`, collection `blld2019_B_structure600`, cosine, HNSW (`chroma_db/`, không commit) |
| Kiểm chứng | `results/index_build.json`: dựng lại index từ cùng file chunk (sha256 `193eae50…`), so với vector Day 6: 489/489 id khớp, cosine min = 1.0 |
| Schema Day 7 | `data/chunks.json` (`id, text, source_id, source, page, metadata`) |

Repo Day 6: <https://github.com/quangvinh12a1/K5-L3B-Day06-2A202604122-DoQuangVinh-DataIngestion>

## Phương pháp retrieval

| Tên | Mô tả |
|---|---|
| `dense` | Query embedding cùng model Day 6 → Chroma, cosine. Có filter `article`/`chapter`/`section`. |
| `bm25` | BM25Okapi (`rank_bm25`), tách âm tiết + bigram âm tiết (xấp xỉ từ ghép tiếng Việt). |
| `hybrid_rrf` | Lấy 20 candidate từ dense và BM25, hợp nhất bằng Reciprocal Rank Fusion (k=60), không cộng score thô. |

Cấu hình trong [configs/configs.json](configs/configs.json).

## Agent

`src/agent.py`: model thật qua OpenRouter (mặc định `openai/gpt-4o-mini`, đặt bằng `AGENT_MODEL`), tool calling với 1 tool `search_law(query, article?, chapter?)`. Agent tự quyết số lượt tìm (≤ `max_searches`). Hết lượt thì tool bị khóa (`tool_choice=none`).
- Context: dedup theo chunk id, theo thứ tự rank, dừng khi vượt `budget` ký tự. Context cuối = mọi chunk đã đưa cho model.
- Trả lời phải có `[chunk-id]` nằm trong context. Nếu không có thì status `abstain`, câu trả lời gốc vẫn lưu ở `raw_answer`. Agent có thể trả lời "KHÔNG ĐỦ BẰNG CHỨNG".
- Trace lưu: tool call, tham số, filter, kết quả (id/rank/score/trang/Điều), chunk thêm vào context, câu trả lời, citation, token, chi phí OpenRouter, thời gian, lỗi.

## Cách chạy (Windows, Python 3.13)

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env      # rồi TỰ điền OPENROUTER_API_KEY bằng Notepad
.venv\Scripts\python -m src.build_index                       # dựng chroma_db/ + data/chunks.json
$env:PYTHONUTF8=1; .venv\Scripts\python -m unittest discover -s tests -v   # test mock (code), không phải benchmark
.venv\Scripts\python -m src.lookup --article 25               # tra chunk để viết benchmark
.venv\Scripts\python -m src.run_bench --config dense_k3 --split dev --no-agent   # chỉ retrieval
.venv\Scripts\python -m src.run_bench --config dense_k3 --split dev             # retrieval + agent
```

Kết quả: `results/<split>/<config>/{retrieval.json, traces.json, summary.json}`.

## Trạng thái

- [x] Kết nối Day 6, 3 phương pháp retrieval, agent, script benchmark, test mock
- [ ] `benchmark/questions.json`: học viên tự viết (xem [benchmark/README.md](benchmark/README.md))
- [ ] Chạy dev, phân tích lỗi, ≥2 cấu hình cải thiện, chốt rồi chạy test
- [ ] Nhãn chấm tay, báo cáo `report/individual/2A202604122_DoQuangVinh.md`
