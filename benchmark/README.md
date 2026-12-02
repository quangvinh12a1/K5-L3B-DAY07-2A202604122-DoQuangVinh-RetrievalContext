# Benchmark Day 7 — do học viên tự viết

File chạy: `benchmark/questions.json` (JSON array UTF-8). **Câu hỏi, đáp án, evidence, câu thiếu bằng chứng và cách chia dev/test do học viên tự viết**; AI không soạn hộ (RULES/BENCHMARK).

Tối thiểu: dev 15 câu có đáp án + 2 câu thiếu evidence; test 5 câu có đáp án + 2 câu thiếu evidence. Chia dev/test **trước** khi chạy thử nghiệm; không xem kết quả test để chỉnh.

## Schema

Câu có đáp án:

```json
{"id": "dev-01", "split": "dev", "question": "...", "expected_answer": "...",
 "gold": [{"source_id": "blld2019", "page": 0, "evidence": "chép NGUYÊN VĂN một đoạn nằm trọn trong MỘT chunk"}]}
```

- `page`, `evidence` lấy bằng `python -m src.lookup --article <số Điều>` hoặc `--grep "<cụm từ>"`; đối chiếu thêm PDF gốc vì text là OCR (giữ nguyên lỗi OCR trong `evidence` để so khớp được).
- Nhiều phần tử trong `gold` = evidence **thay thế** (khớp một cái là hit). Câu cần nhiều đoạn cùng lúc: ghi thêm trường `gold_required` và cách chấm; metric tự động hiện chỉ hỗ trợ evidence thay thế, phần còn lại chấm tay.
- Tùy chọn `filter` (vd. `{"article": 25}`) chỉ khi **người dùng** nêu rõ trong câu hỏi; cấu hình có `use_user_filter: true` mới dùng.

Câu thiếu bằng chứng:

```json
{"id": "dev-u1", "split": "dev", "question": "...", "answerable": false,
 "expected_behavior": "search_and_abstain", "absence_reason": "đã kiểm tra bằng cách ... trong toàn bộ Bộ luật"}
```

Ưu tiên câu gần chủ đề; ghi cách đã kiểm tra trong tài liệu (vd. `--grep` các từ khóa), không kết luận thiếu chỉ vì top-k không tìm thấy.

## Nhãn chấm tay (sau khi chạy)

`benchmark/reviews/<split>_<config>.json` theo `starter/README.md` §4: `query_id`, `answer_grade` (0/1/2, câu có đáp án), `abstention_correct` (câu thiếu evidence), `citation_support` (đúng/sai cho từng citation), `context_grade` (0/1/2) và `reason`. Học viên tự đọc trace và chấm.
