# Plan recruitment-ai: embedding tin tuyển dụng (giai đoạn 6, UC-26)

## Ngữ cảnh cho phiên mới

- Repo `D:\recruitment-ai`, worker Python chạy cạnh backend `D:\recruitment-be`. Quy ước giống [plan giai đoạn 5](plan-giai-doan-5.md).
- **Hợp đồng**: `D:\recruitment-be\docs\ai-service-contract.md`, mục 3.1, 3.2 (bước 8) và **8A (EMBED_JOB)**. Plan tổng giai đoạn 6 (gồm phía Java và các quyết định Q1 đến Q23): `D:\recruitment-be\docs\plan-uc-23-28-tin-tuyen-dung.md`. Hai file này chỉ có trên máy.
- Phía Java (UC-23 đến UC-28) thêm `EMBED_JOB` mỗi lần nhà tuyển dụng đăng tin (`PUBLISH`). Worker không tự thêm `EMBED_JOB`.

## Quyết định liên quan (đã chốt 08/12/2026)

| # | Nội dung |
|---|---|
| Q1 | Văn bản tin dùng tiền tố e5 **`query: `**, CV giữ `passage: `. Chọn bằng `scripts/try_job_prefix.py` trên CV 13, 14, 15, 21: cách này xếp đúng 27/30 cặp với tin tự viết và 31/40 với tin thật lấy từ TopCV, hơn cả hai `passage:` (23/30, 29/40) và cả hai `query:` (20/30, 19/40). Không phải tính lại vector CV. |
| Q2, Q3 | Chuỗi đầu vào: `query: Title: …`, `Skills: …` (sắp theo `skill_id`), yêu cầu, mô tả; phần rỗng bỏ cả dòng. `source_hash` là SHA-256 của cả chuỗi. |
| Q5 | Tin không còn đăng lúc xử lý (`status <> 'PUBLISHED'` hoặc `expires_at <= NOW(6)`): `SUCCEEDED` với `Skipped: job not published`. Không xoá point khi tin đóng; giai đoạn 7 lọc bằng MySQL. |
| Q6 | Collection `jobs_mv{model_version_id}`, cùng model embedding và cùng `model_versions` với CV. Point id UUID v5 `job:{job_id}:{model_version_id}`, cùng namespace với CV. Payload `job_id`, `company_id`, `model_version_id`, `source_hash`. |

## Thay đổi (nhánh `feat/job-embedding`)

| File | Việc |
|---|---|
| `scripts/try_job_prefix.py`, `scripts/job_prefix_samples.json` | Thử nghiệm Q1 (chỉ đọc DB) |
| `app/queue.py` | Thêm `EMBED_JOB`; `Job.job_id`; `claim` lấy `job_id`; `enqueue` nhận `resume_id` hoặc `job_id` theo loại tác vụ |
| `app/embed/vector_store.py` | Tổng quát cho hai loại: `collection_name(mv, kind)`, `point_id`, `upsert`; `upsert_job`. Tên collection và point id của CV không đổi |
| `app/tasks/embed_job.py` | UC-26 theo mục 8A |
| `app/main.py` | Đăng ký `EMBED_JOB`; hai task embedding dùng chung model và `VectorStore`; log ghi `job {id}` |
| `scripts/enqueue.py` | `--task EMBED_JOB` nhận id tin; `--status` xem tin, tác vụ và vector |
| `tests/test_embed_job.py`, `tests/test_queue.py` | Test không cần MySQL |

## Chạy thử (M6)

Kịch bản đầy đủ ở `D:\recruitment-be\docs\test-tay-uc-23-28.md`. Tóm tắt phía worker: đăng tin qua API → `python -m app.main` → log `EMBED_JOB … job 40 … DONE` → `python scripts\enqueue.py 40 --task EMBED_JOB --status` thấy point trong `jobs_mv{id}` → tạm dừng, sửa, đăng lại → `source_hash` đổi, point id giữ nguyên.

## Ngoài phạm vi

Xoá point khi tin đóng hoặc hết hạn; tính lại vector tin khi admin đổi tên kỹ năng; chia tin dài thành nhiều đoạn (tin TopCV thường 666 đến 749 token, model đọc 512 token đầu); matching (giai đoạn 7).
