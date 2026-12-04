# recruitment-ai

Service Python phân tích CV cho backend [recruitment-be](../recruitment-be) (đồ án tốt nghiệp).

- Đọc CV (PDF, DOCX) đã tải lên Cloudinary.
- Trích thông tin và kỹ năng bằng LLM chạy local (Ollama) kết hợp từ điển kỹ năng trong MySQL (UC-20).
- Tạo embedding cho CV và lưu vào Qdrant (UC-21).

Service không mở cổng HTTP. Nó là một worker lấy tác vụ từ bảng `ai_processing_jobs` trong MySQL dùng chung với backend. Chi tiết: [docs/plan-giai-doan-5.md](docs/plan-giai-doan-5.md).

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
ollama pull qwen3:4b
docker compose up -d        # Qdrant, dashboard ở http://localhost:6333/dashboard
```

## Kiểm tra kết nối

```powershell
python scripts\check_connections.py
```

MySQL là bắt buộc; Ollama và Qdrant chưa chạy thì chỉ hiện cảnh báo.

## Thử trích xuất trên CV ở máy

Đặt CV mẫu vào `samples/` rồi chạy (cần MySQL để đọc từ điển kỹ năng, không ghi gì vào DB):

```powershell
python scripts\try_extract.py samples\cv1.pdf
python scripts\try_extract.py samples\*.pdf samples\*.docx --output result.json
python scripts\try_extract.py samples\cv1.docx --show-text --output result.json
```

Kết quả là JSON: loại file, số ký tự, có bị cắt không, danh sách kỹ năng tìm thấy theo từ điển. Dùng `--output` thay cho `>` của PowerShell (`>` làm hỏng tiếng Việt), rồi mở `result.json` bằng VS Code.

## Chạy test

```powershell
pytest -m "not db"          # không cần MySQL
pytest                      # gồm cả test cần MySQL
```

## Cấu trúc

| Thư mục | Nội dung |
|---|---|
| `app/` | Code của worker |
| `scripts/` | Script chạy tay: kiểm tra kết nối, thử trích xuất, thêm tác vụ |
| `tests/` | Test pytest |
| `samples/` | CV mẫu để thử (không commit) |
| `docs/` | Plan và tài liệu |
