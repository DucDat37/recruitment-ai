# Giai đoạn 7, phần Python: chấm điểm cặp CV–tin

Kế hoạch đầy đủ (quyết định Q1 đến Q15, thử nghiệm M7.0, phần Java) nằm ở `recruitment-be/docs/plan-uc-29-33-matching-goi-y.md`. Quy tắc hợp đồng nằm ở `recruitment-be/docs/ai-service-contract.md`, các mục 3.1, 5 và 8B. Tài liệu này chỉ mô tả phần Python.

## Phạm vi

- **UC-29:** tác vụ `MATCH_RESUME` (một CV với mọi tin đang hiện) và `MATCH_JOB` (một tin với mọi CV hợp lệ của mọi ứng viên). Kết quả ghi vào `match_results`.
- **UC-33, phía Python:** cặp có cả `resume_source_hash` và `job_source_hash` trùng với dòng đã lưu thì bỏ qua, không tính lại.
- Java chỉ đọc `match_results` (UC-30 đến UC-32, nằm ở PR của recruitment-be).

## Tác vụ được thêm

- Sau `EMBED_RESUME` hoặc `EMBED_JOB` thành công, trong cùng transaction ghi kết quả, worker thêm `MATCH_RESUME` hoặc `MATCH_JOB`. Việc này xảy ra cả khi vector không đổi, vì trọng số kỹ năng của tin có thể đổi mà vector không đổi.
- Không thêm nếu đã có tác vụ cùng loại đang `QUEUED` cho cùng đích. Tác vụ đang `RUNNING` không tính.
- Đích không còn hợp lệ lúc chạy thì bỏ qua, đặt `SUCCEEDED` với `Skipped: resume not active` (CV đã xóa, chưa `DONE`, không có vector, hoặc ứng viên không `ACTIVE`) hoặc `Skipped: job not published` (tin không đăng, hết hạn, công ty chưa `VERIFIED`, hoặc không có vector).

## Công thức (quyết định Q7)

```
skill_score    = Σ(wᵢ · cóᵢ) / Σwᵢ          wᵢ = weight × 1 (bắt buộc) hoặc × 0.5 (không bắt buộc)
semantic_score = clamp((cos − L) / (H − L), 0, 1)
score          = α · skill_score + (1 − α) · semantic_score      làm tròn 5 chữ số
```

Giá trị chốt bằng thử nghiệm M7.0 (09/12/2026): **α = 0.8, L = 0.75, H = 0.92**, hệ số kỹ năng không bắt buộc 0.5. `minScore = 0.2` không dùng ở Python: Python lưu mọi cặp (Q5), Java lọc khi tạo lượt gợi ý.

Cấu hình đọc từ biến môi trường (`app/config.py`): `MATCH_ALPHA`, `MATCH_LOW`, `MATCH_HIGH`, `MATCH_OPTIONAL_SKILL_FACTOR`.

Hash của tin (Q6) là SHA-256 của `job_embeddings.source_hash`, một dòng xuống, rồi mỗi kỹ năng một dòng `skill_id:is_required:weight` theo thứ tự `skill_id`. Hash của CV là `resume_embeddings.source_hash`.

## Thiết lập `model_versions`

Worker tạo một dòng `MATCHING` (`model_name = skill-semantic`, `version = 1`) với `metrics` gồm α, L, H, hệ số kỹ năng và id của model embedding. Nếu một trong các giá trị này khác với dòng đã có, worker dừng với thông báo lỗi. Muốn đổi tham số thì tăng `MODEL_VERSION` trong `app/match/score.py`, để kết quả cũ không bị ghi đè.

## Cấu trúc code

| File | Nội dung |
|---|---|
| `app/match/score.py` | Hàm thuần: cosine, điểm kỹ năng, điểm ngữ nghĩa, tổng điểm, `explanation`, `MatchWeights` |
| `app/match/candidates.py` | Đọc CV và tin hợp lệ, kỹ năng, cặp đã lưu, hash của tin, số tháng kinh nghiệm |
| `app/match/results.py` | Ghi `match_results` (`INSERT ... ON DUPLICATE KEY UPDATE`) |
| `app/tasks/match_resume.py`, `match_job.py` | Tác vụ `MATCH_RESUME` và `MATCH_JOB` |
| `app/tasks/match_common.py` | Lấy vector bắt buộc từ Qdrant, báo lỗi vĩnh viễn nếu thiếu |
| `app/embed/vector_store.py` | `get_vectors`: đọc vector theo lô từ Qdrant, không tính lại |
| `app/queue.py` | Thêm hai loại tác vụ, `enqueue_once` (không thêm trùng khi đang `QUEUED`) |
| `app/tasks/embed_resume.py`, `embed_job.py` | Thêm tác vụ matching sau khi nhúng vector |
| `app/model_registry.py` | Dòng `MATCHING` kèm metrics, kiểm tra khi khác cài đặt |
| `scripts/enqueue.py` | `--task MATCH_RESUME` và `MATCH_JOB`; `--status` in số cặp và điểm cao nhất |
| `scripts/try_match_weights.py` | Thử nghiệm M7.0 (chỉ đọc) |

## Lỗi và xử lý

- Vector của CV bắt buộc không có trong Qdrant: lỗi `VECTOR_NOT_FOUND` (vĩnh viễn). Chạy lại `EMBED_RESUME` hoặc `EMBED_JOB` để tạo lại.
- Vector của đối tượng còn lại không có trong Qdrant: cặp đó bị bỏ qua trong lần chạy này và số lượng được ghi vào log.
- Qdrant không kết nối được: lỗi tạm thời, tác vụ được thử lại.

Log mỗi tác vụ chỉ gồm id, số cặp đã tính, số cặp bỏ qua vì không đổi, số vector thiếu và thời gian. Không ghi nội dung CV.

## Chạy thử

```powershell
pytest -m "not db"                                   # không cần MySQL, Qdrant hay Ollama
python scripts\enqueue.py 13 --task MATCH_RESUME     # chấm điểm CV 13 với mọi tin đang đăng
python scripts\enqueue.py 40 --task MATCH_JOB        # chấm điểm tin 40 với mọi CV hợp lệ
python scripts\enqueue.py 40 --task MATCH_JOB --status
```

Điều cần kiểm tra trên dữ liệu thử (CV 13, 14, 15, 21 và tin 1, 2) ở bước M7: CV 21 (thiết kế web) xếp tin 2 trên tin 1, và CV Java xếp tin 1 đầu. Chưa chạy được trong môi trường này vì không có MySQL, Qdrant và model; kết quả thật sẽ ghi trong `test-tay-uc-29-33.md`.

## Giới hạn đã biết

- Số cặp bằng số CV nhân số tin, quét toàn bộ mỗi lần. Đủ cho dữ liệu thử; chưa có chỉ mục theo lô.
- Hai worker hoàn tất cùng lúc có thể cùng thêm một tác vụ matching. Lần chạy thừa không đổi kết quả nhờ kiểm tra hash.
- CV 14 là Marketing Manager nhưng vẫn khớp Frontend ở mức ngữ nghĩa (giới hạn của model); quyết định giữ hay sửa nhãn nằm ở plan.
