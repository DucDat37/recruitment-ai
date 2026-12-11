# recruitment-ai

Service Python phân tích CV cho backend [recruitment-be](../recruitment-be) (đồ án tốt nghiệp).

- Đọc CV (PDF, DOCX) đã tải lên Cloudinary.
- Trích thông tin và kỹ năng bằng LLM chạy local (Ollama) kết hợp từ điển kỹ năng trong MySQL (UC-20).
- Tạo embedding cho CV và lưu vào Qdrant (UC-21).
- Tạo embedding cho tin tuyển dụng đã đăng (UC-26, giai đoạn 6).
- Tính số liệu đánh giá Precision@K, Recall@K và NDCG@K cho từng phiên bản matching (UC-50, giai đoạn 11).

Service không mở cổng HTTP. Nó là một worker lấy tác vụ từ bảng `ai_processing_jobs` trong MySQL dùng chung với backend. Chi tiết: [docs/plan-giai-doan-5.md](docs/plan-giai-doan-5.md), [docs/plan-giai-doan-6.md](docs/plan-giai-doan-6.md).

## Cài đặt (Windows, PowerShell)

Cần có: Python 3.13, MySQL đã chạy migration của recruitment-be, Ollama, Docker Desktop (cho Qdrant).

```powershell
cd D:\recruitment-ai
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env      # rồi điền DB_PASSWORD, CLOUDINARY_URL
```

Nếu PowerShell chặn `Activate.ps1`, chạy một lần: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

Model LLM và Qdrant:

```powershell
ollama pull qwen3:8b        # model mặc định
ollama pull qwen3:4b        # không bắt buộc, nhanh hơn nhưng kém chính xác hơn
docker compose up -d        # Qdrant, dashboard ở http://localhost:6333/dashboard
```

## Kiểm tra kết nối

```powershell
python scripts\check_connections.py
```

MySQL là bắt buộc; Ollama và Qdrant chưa chạy thì chỉ hiện cảnh báo.

## Thử trích xuất trên CV ở máy

Đặt CV mẫu vào `samples/` rồi chạy. Cần MySQL để đọc từ điển kỹ năng (không ghi gì vào DB) và Ollama đang chạy:

```powershell
python scripts\try_extract.py samples\*.pdf samples\*.docx --output result.json
python scripts\try_extract.py samples\*.pdf --model qwen3:8b --output result-8b.json
python scripts\try_extract.py samples\cv1.docx --no-llm --show-text --output result.json
```

- Mặc định dùng model trong `LLM_MODEL`; `--model` để thử model khác mà không sửa `.env`.
- `--no-llm`: chỉ dùng từ điển kỹ năng và regex, không gọi Ollama.
- `--show-text`: kèm text đọc được từ file, để kiểm tra phần đọc PDF/DOCX.

Mỗi CV có `extractedData` (đúng khung lưu vào `resume_extractions`), `confidence`, và `llm` gồm số lần gọi, số giây, số token sinh ra (để so tốc độ giữa các model). Chạy bằng CPU nên mỗi CV có thể mất một đến vài phút. Dùng `--output` thay cho `>` của PowerShell (`>` làm hỏng tiếng Việt), rồi mở file JSON bằng VS Code.

## Chạy worker

Cần MySQL, `CLOUDINARY_URL` trong `.env` (giống giá trị bên recruitment-be), Ollama và Qdrant đang chạy:

```powershell
docker compose up -d        # Qdrant, chỉ cần chạy một lần (tự bật lại cùng Docker Desktop)
python -m app.main
```

Lần đầu khởi động, worker tải model embedding `intfloat/multilingual-e5-base` (khoảng 1 GB) vào cache của Hugging Face, nên mất vài phút; các lần sau chỉ nạp từ cache.

Worker lấy tác vụ trong `ai_processing_jobs`:
- `PARSE_RESUME` (UC-20): tải CV từ Cloudinary, trích xuất rồi ghi `resume_extractions`, `resume_skills`, đặt `parse_status = DONE` và thêm tác vụ `EMBED_RESUME`.
- `EMBED_RESUME` (UC-21): tính vector của CV, ghi vào Qdrant (collection `resumes_mv{model_version_id}`, xem ở http://localhost:6333/dashboard) và `resume_embeddings`. CV không đổi (cùng `source_hash`) thì không tính lại.
- `EMBED_JOB` (UC-26): recruitment-be thêm khi nhà tuyển dụng đăng tin. Worker tính vector của tin (tiền tố `query: `, khác CV), ghi vào Qdrant (collection `jobs_mv{model_version_id}`) và `job_embeddings`. Tin không còn đăng lúc xử lý thì bỏ qua; tin không đổi thì không tính lại.
- `MATCH_RESUME` và `MATCH_JOB` (UC-29): tính điểm cặp CV–tin (điểm kỹ năng trộn với điểm ngữ nghĩa lấy cosine từ Qdrant, không tính lại vector) và ghi `match_results`. Mỗi `EMBED_RESUME` hoặc `EMBED_JOB` thành công thêm một tác vụ matching cùng transaction. Cặp có cả hai hash không đổi thì bỏ qua. Công thức và tham số: `docs/plan-giai-doan-7.md`.

Phiên bản embedding mới: worker đăng ký ở trạng thái `DRAFT`, tính lại vector cho dữ liệu cũ, rồi mới chuyển sang `ACTIVE` và cho phiên bản cũ nghỉ trong cùng một transaction. Matching chờ cho đến khi phiên bản embedding đã `ACTIVE`.

Đánh giá mô hình (UC-50) không đi qua `ai_processing_jobs`. Worker kiểm tra mỗi 10 phút khi rảnh; chạy khi chưa có số liệu nào hoặc số liệu mới nhất đã cũ hơn 24 giờ. Mỗi lần chạy tính Precision@K, Recall@K và NDCG@K cho mọi phiên bản MATCHING, ghi ba dòng (K = 5, 10, 20) vào `evaluation_results`. Ứng viên chưa bấm gợi ý nào thì bị loại khỏi số liệu và được đếm trong `excluded_candidates`. Công thức nằm ở `app/evaluation/metrics.py`, logic chạy ở `app/evaluation/job.py`.

Ctrl+C: làm xong tác vụ đang chạy rồi dừng; bấm lần nữa để dừng ngay (tác vụ dở được trả về hàng đợi sau `STALE_JOB_MINUTES` phút). Log chỉ ghi id, loại tác vụ, kết quả và thời gian, không ghi nội dung CV.

Chưa có phía Java tạo tác vụ thì thêm bằng tay (CV phải đã tải lên qua API của recruitment-be):

```powershell
python scripts\enqueue.py --latest          # PARSE_RESUME cho CV mới nhất
python scripts\enqueue.py 12 15             # cho CV id 12 và 15
python scripts\enqueue.py --status 12       # xem parse_status, các tác vụ và bản trích xuất của CV 12
python scripts\enqueue.py 40 --task EMBED_JOB            # EMBED_JOB cho tin tuyển dụng 40
python scripts\enqueue.py 40 --task EMBED_JOB --status   # trạng thái tin 40, các tác vụ và vector của nó
python scripts\enqueue.py 12 --task MATCH_RESUME          # chấm điểm CV 12 với mọi tin đang đăng
python scripts\enqueue.py 40 --task MATCH_JOB --status    # số cặp đã tính và điểm cao nhất của tin 40
```

## Chạy test

```powershell
pytest -m "not db"          # không cần MySQL
pytest                      # gồm cả test cần MySQL
```

Test cần MySQL (`tests/test_worker_db.py`) tự tạo user, CV và dòng `model_versions` riêng rồi xóa đi. Nếu đang có tác vụ AI `QUEUED` hoặc `RUNNING` thì các test này tự bỏ qua để không lấy mất tác vụ thật.

## Cấu trúc

| Thư mục | Nội dung |
|---|---|
| `app/` | Code của worker |
| `scripts/` | Script chạy tay: kiểm tra kết nối, thử trích xuất, thêm tác vụ, so tiền tố e5 cho tin (`try_job_prefix.py`) |
| `tests/` | Test pytest |
| `samples/` | CV mẫu để thử (không commit) |
| `docs/` | Plan và tài liệu |
