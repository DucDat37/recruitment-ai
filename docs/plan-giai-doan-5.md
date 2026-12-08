# Plan recruitment-ai: AI xử lý CV (giai đoạn 5, UC-20 và UC-21)

## Ngữ cảnh cho phiên mới

- Repo này nằm ở `D:\recruitment-ai`. Đây là service Python xử lý CV cho đồ án tốt nghiệp, chạy cạnh backend Java `D:\recruitment-be` (Spring Boot, MySQL 8, Flyway).
- **Hợp đồng giữa hai bên**: `D:\recruitment-be\docs\ai-service-contract.md` (tách ra từ plan tổng ngày 08/12/2026). Plan tổng của giai đoạn 5, gồm cả phía Java: `D:\recruitment-be\docs\plan-uc-19-22-ai-xu-ly-cv.md`. Khi plan này và hợp đồng lệch nhau thì hợp đồng đúng; sửa hợp đồng trước rồi mới sửa code. Thư mục `docs/` của recruitment-be không được git theo dõi, nên hai file này chỉ có trên máy.
- Service này **không mở HTTP**. Nó là một worker: lấy tác vụ từ bảng `ai_processing_jobs` trong MySQL, xử lý, ghi kết quả lại MySQL và Qdrant.
- Backend Java sở hữu schema (Flyway). Repo này **không tạo, không sửa bảng**.

Quy ước (giống recruitment-be):
- Không commit thẳng lên `main`. Mỗi mốc một nhánh (`feat/*`, `fix/*`, `chore/*`, `docs/*`) và một PR. Conventional Commits bằng tiếng Anh, không kèm dòng Co-Authored-By hay Claude-Session.
- Code, comment, docstring, log, `error_message` ghi vào DB: tiếng Anh. Tài liệu trong `docs/`: tiếng Việt.
- Không ghi nội dung CV (text, email, số điện thoại) vào log.
- Sandbox của Claude không chạy được Ollama, model và MySQL trên máy người dùng. Người dùng tự chạy lệnh test trên Windows (PowerShell).

## Quyết định

| # | Nội dung | Trạng thái |
|---|---|---|
| D1 | Python trong repo riêng, trao đổi với Java qua MySQL (`ai_processing_jobs` làm hàng đợi) | Đã chốt 04/12/2026 |
| D2 | Trích xuất bằng LLM chạy local qua **Ollama**, không tự train, không gọi API ngoài | Đã chốt 04/12/2026 |
| D3 | Dữ liệu không rời máy nên **không che** email, số điện thoại trước khi gửi LLM | Đã chốt 04/12/2026 |
| D4 | Model LLM: máy có 16 GB RAM, theo tên máy (MSI Modern 15 A5M) là chip đồ họa tích hợp, không GPU rời, nên chạy bằng CPU. Chốt **`qwen3:8b`** làm mặc định: lần chạy thử 07/12/2026 (timeout 600 giây) ra kết quả đủ trên cả 8 CV mẫu có chữ, mỗi CV khoảng 107 đến 212 giây (`qwen3:4b` khoảng 60 đến 115 giây). Trên CV không có mục kinh nghiệm, 8b không xếp đồ án vào `experience` như 4b. Cần nhanh thì vẫn chạy được 4b bằng `--model qwen3:4b` hoặc `LLM_MODEL` | Đã chốt 07/12/2026 |
| D5 | Kho vector: Qdrant chạy bằng Docker (`docker compose up -d`, Docker Desktop đã cài) | Đã chốt 07/12/2026 |
| D6 | Model embedding: `intfloat/multilingual-e5-base` (768 chiều, tối đa 512 token), chạy CPU; `model_versions`: `task = EMBEDDING`, `version = 1` | Đã chốt 07/12/2026 |
| D7 | Python tự đăng ký dòng `model_versions` của mình lúc khởi động (khớp Q5 của hợp đồng). Dòng mới đặt `ACTIVE`; dòng đã có thì dùng nguyên, không đổi trạng thái dòng khác. M3 đăng ký dòng trích xuất (`LLM_MODEL` + `prompt-v1`), M4 thêm dòng embedding | Đã chốt 07/12/2026 |
| D8 | Khung `extracted_data` v1 như mục "Khung dữ liệu", có thêm `awards` (giải thưởng) | Đã chốt 06/12/2026 |
| D9 | Máy có Python 3.10.8, 3.13.5, 3.14.2 và Python Launcher. Dùng **3.13** (thư viện ML hỗ trợ ổn định nhất): `py -3.13 -m venv .venv`. Quản lý gói bằng `requirements.txt` | Đề xuất |

## Kiến trúc

```
                ┌──────────────── recruitment-ai (worker) ────────────────┐
MySQL           │ queue.claim() ─► tasks/parse_resume ─► storage (Cloudinary)│
ai_processing_  │                     │                 extract/text        │
jobs  ◄─────────┤                     │                 extract/dictionary  │
                │                     │                 extract/llm ──► Ollama (localhost:11434)
resume_*  ◄─────┤                     └─► extract/merge ─► ghi MySQL        │
                │ queue.claim() ─► tasks/embed_resume ─► embed/model         │
                │                                       embed/vector_store ─► Qdrant (localhost:6333)
                └─────────────────────────────────────────────────────────────┘
```

Một tiến trình, xử lý **một tác vụ một lúc** (LLM đã dùng hết CPU/GPU). Chạy nhiều tiến trình vẫn an toàn nhờ `SKIP LOCKED`, nhưng không cần.

## Cài đặt trên máy (Windows)

1. Python 3.13: `py -3.13 --version` (máy có nhiều bản, luôn tạo venv bằng `py -3.13`).
2. Ollama từ ollama.com, rồi `ollama pull qwen3:8b` (model mặc định, D4). `qwen3:4b` không bắt buộc, chỉ cần khi muốn chạy nhanh hơn. Thử: `ollama run qwen3:8b`.
3. Docker Desktop, chạy Qdrant bằng `docker compose up -d` (file `docker-compose.yml` trong repo).
4. MySQL dùng chung với recruitment-be (`recruitment_db`), backend Java đã chạy migration.
5. `py -3.13 -m venv .venv`, `.\.venv\Scripts\Activate.ps1`, `pip install -r requirements.txt`.
6. Chép `.env.example` thành `.env`, điền biến.

Biến môi trường (`app/config.py`, đọc bằng `pydantic-settings`):

| Biến | Mặc định | Ghi chú |
|---|---|---|
| `DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USERNAME`, `DB_PASSWORD` | `localhost`, `3306`, `recruitment_db`, `root`, (bắt buộc) | Khi deploy dùng user MySQL riêng |
| `CLOUDINARY_URL` | (bắt buộc) | Giống bên Java |
| `OLLAMA_URL` | `http://localhost:11434` | |
| `LLM_MODEL` | `qwen3:8b` | Chốt 07/12/2026 (D4) |
| `LLM_NUM_CTX` | `8192` | |
| `LLM_TIMEOUT_SECONDS` | `600` | CPU chậm thì tăng; `qwen3:8b` trên CV dài có lúc quá 300 giây |
| `QDRANT_URL` | `http://localhost:6333` | |
| `EMBEDDING_MODEL` | `intfloat/multilingual-e5-base` | |
| `POLL_INTERVAL_SECONDS` | `3` | Hàng đợi rỗng thì ngủ bấy lâu |
| `STALE_JOB_MINUTES` | `15` | Tác vụ `RUNNING` quá lâu coi là treo |
| `MAX_TEXT_CHARS` | `15000` | Cắt text CV dài, thêm cảnh báo `TRUNCATED` |

## Cấu trúc thư mục

```
recruitment-ai/
  README.md               # cài đặt, chạy, test
  AGENTS.md, CLAUDE.md    # quy ước cho AI agent (giống recruitment-be)
  requirements.txt
  .env.example
  .gitignore              # .env, .venv, samples/, __pycache__
  docker-compose.yml      # Qdrant
  docs/
    plan-giai-doan-5.md
  app/
    main.py               # khởi động, đăng ký model_versions, vòng lặp worker, dừng êm khi Ctrl+C
    config.py
    db.py                 # kết nối PyMySQL, helper transaction
    queue.py              # claim, succeed, fail, retry, requeue_stale, enqueue
    errors.py             # PermanentError, TransientError
    normalize.py          # bản Python của SkillNormalizer
    model_registry.py     # đảm bảo dòng model_versions
    storage.py            # tải file CV từ Cloudinary
    extract/
      text.py             # PDF, DOCX → text
      dictionary.py       # đối chiếu từ điển skills/skill_aliases
      schemas.py          # Pydantic: LlmResumeResult, ExtractedData
      prompts/resume_v1.txt
      llm.py              # gọi Ollama với format = JSON schema
      merge.py            # gộp LLM + từ điển, confidence, số tháng kinh nghiệm
    embed/
      model.py            # nạp sentence-transformers một lần
      vector_store.py     # Qdrant: tạo collection, upsert point
    tasks/
      parse_resume.py     # UC-20
      embed_resume.py     # UC-21
  scripts/
    try_extract.py        # chạy trích xuất trên 1 file ở máy, in JSON (không cần DB)
    enqueue.py            # thêm tác vụ PARSE_RESUME/EMBED_RESUME bằng tay để test
  samples/                # CV mẫu, không commit
  tests/
    test_normalize.py
    test_dictionary.py
    test_text.py
    test_merge.py
    test_llm.py           # mock client Ollama
    test_queue.py         # cần MySQL, đánh dấu @pytest.mark.db
```

Thư viện: `pymysql`, `pydantic`, `pydantic-settings`, `python-dotenv`, `cloudinary`, `requests`, `pymupdf`, `python-docx`, `ollama`, `sentence-transformers`, `qdrant-client`, `pytest`.

## Hợp đồng với Java (tóm tắt)

Đầy đủ ở `recruitment-be/docs/ai-service-contract.md`. Những điểm bắt buộc:
- Chỉ ghi: `ai_processing_jobs` (trạng thái, thêm `EMBED_RESUME`), `resumes.parse_status`, `model_versions` (dòng của mình), `resume_extractions`, `resume_skills`, `resume_embeddings`. Chỉ đọc: `resumes`, `skills`, `skill_aliases`.
- Mọi thời gian dùng `NOW(6)` trong SQL.
- Lấy việc: `SELECT ... WHERE status='QUEUED' AND task_type IN ('PARSE_RESUME','EMBED_RESUME') AND attempts < max_attempts ORDER BY created_at LIMIT 1 FOR UPDATE SKIP LOCKED`, rồi `RUNNING`, `attempts + 1`, `started_at = NOW(6)`.
- Lỗi tạm thời: về `QUEUED` nếu còn lượt, hết lượt thì `FAILED`. Lỗi vĩnh viễn: `FAILED` ngay. `PARSE_RESUME` kết thúc `FAILED` thì `resumes.parse_status = 'FAILED'`.
- CV đã xóa mềm: `SUCCEEDED`, `error_message = 'Skipped: resume deleted'`.
- Chuẩn hoá kỹ năng giống hệt `SkillNormalizer` bên Java.

## Khung dữ liệu

**LLM trả về** (`LlmResumeResult`, truyền `model_json_schema()` vào `format` của Ollama):
`language`, `contact { fullName, email, phone, location }`, `headline`, `education[] { school, degree, major, startYear, endYear, gpa }`, `experience[] { company, title, startDate, endDate, isCurrent }`, `projects[] { name, role, technologies[] }`, `certifications[] { name, issuer, year }`, `awards[] { name, issuer, year }`, `languages[] { name, level }`, `skills[]` (chuỗi đúng như trong CV). Schema gửi cho Ollama đánh dấu mọi khoá là bắt buộc (cho phép `null`) để model nhỏ không bỏ sót mục; Pydantic vẫn nhận JSON thiếu khoá. Không có đoạn mô tả tự do (`summary`, mô tả công việc, mô tả dự án): thử trên 9 CV mẫu, câu trả lời dài 600 đến 1100 token mà phần lớn là mô tả, trong khi text đầy đủ đã có ở `extracted_text` (chốt 07/12/2026).

**Lưu vào `resume_extractions.extracted_data`** (`ExtractedData`) = các trường trên, cộng:
- `schemaVersion: 1`.
- `contact.email`, `contact.phone`: ưu tiên kết quả regex; không có thì chỉ giữ giá trị của LLM khi hợp lệ (email đúng định dạng, số điện thoại 8 đến 15 chữ số). Regex chỉ tìm số Việt Nam (`0` hoặc `+84` rồi 9 đến 10 chữ số). Số lưu luôn chỉ có chữ số (có thể có `+` ở đầu): số Việt Nam bắt đầu bằng `0`, số khác do LLM trả về giữ `+` nếu có (`123-456-7890` → `1234567890`), chốt 08/12/2026.
- `totalExperienceMonths`: tính bằng code, tính cả tháng bắt đầu lẫn tháng kết thúc, gộp các khoảng trùng nhau, `endDate = null` thì tính tới tháng hiện tại. Có kinh nghiệm nhưng không đọc được ngày nào thì `null`; không có kinh nghiệm thì `0`.
- `skills[] { skillId, name, matchedText, confidence, source }` với `source` là `LLM`, `DICTIONARY` hoặc `BOTH`.
- `unmatchedSkills[]`: kỹ năng LLM tìm được nhưng không có trong từ điển.
- `warnings[]`: `LLM_UNAVAILABLE`, `LLM_INVALID_OUTPUT`, `LOW_TEXT` (dưới 300 ký tự không tính khoảng trắng), `TRUNCATED`.

Ví dụ đầy đủ ở `recruitment-be/docs/ai-service-contract.md`.

## Chi tiết từng phần

### normalize.py
NFD, bỏ dấu kết hợp, `đ`/`Đ` → `d`, chữ thường, trim, gộp khoảng trắng. Test dùng **đúng các ví dụ** trong `SkillNormalizerTest` của Java: `"Giao tiếp"→"giao tiep"`, `"Đà Nẵng"→"da nang"`, `"  Java    Script "→"java script"`, `"C++"→"c++"`, `"C#"→"c#"`, `"Node.js"→"node.js"`, `".NET"→".net"`.

### extract/text.py
- PDF: PyMuPDF, lấy text theo từng trang, giữ xuống dòng.
- DOCX: python-docx, cả đoạn văn lẫn ô trong bảng (nhiều mẫu CV dùng bảng để chia cột).
- Nhận loại file theo nội dung (giống Java): `%PDF-` hoặc ZIP có `word/document.xml`.
- Text sau khi gộp khoảng trắng dưới 50 ký tự: `PermanentError("NO_TEXT")` (PDF dạng ảnh).
- Dài hơn `MAX_TEXT_CHARS`: cắt, cảnh báo `TRUNCATED`.

### extract/dictionary.py
- Nạp `skills` và `skill_aliases` một lần mỗi tác vụ (từ điển có thể đổi qua UC-08).
- Chuẩn hoá text CV, tìm từng mục theo ranh giới: ký tự trước và sau không phải chữ, số, `+`, `#`, `.`; riêng `.` ở cuối câu thì bỏ qua. Nhờ vậy `java` không khớp `javascript`, `c` không khớp `c++`.
- Tên dễ nhầm (`c`, `r`, `go`, `node`, `express`, `oracle`, `js`, `ts`, `py`...: danh sách trong code) chỉ tính khi nằm trong mục kỹ năng của CV (dòng tiêu đề chứa `ky nang`, `skills`, `technical`, `cong nghe`...).
- Trả về: `skill_id`, `matched_text`, có nằm trong mục kỹ năng không, số lần xuất hiện.

### extract/llm.py và prompt
- Gọi `ollama.Client(host=OLLAMA_URL).chat(model, messages, format=LlmResumeResult.model_json_schema(), think=False, options={temperature: 0, num_ctx: LLM_NUM_CTX})`, có timeout.
- Prompt (`prompts/resume_v1.txt`, viết tiếng Anh, model tuân thủ tốt hơn): vai trò trích xuất CV; trả đúng schema; không bịa, thiếu thì `null` hoặc `[]`; ngày `YYYY-MM`, chỉ có năm thì `YYYY-01`; còn làm thì `endDate = null`, `isCurrent = true`; giữ nguyên ngôn ngữ gốc; `skills` chỉ gồm kỹ năng cụ thể (công nghệ, công cụ, kỹ năng mềm có tên rõ), không gồm câu mô tả, tách "Java (Spring Boot)" thành hai mục; dự án không đưa vào `experience`; ngoại ngữ chỉ lấy khi CV ghi rõ; bỏ qua người tham chiếu; website không phải email; chứng chỉ và giải thưởng tách hai danh sách.
- Kiểm tra bằng `LlmResumeResult.model_validate_json`. Sai thì thử lại một lần, gửi kèm lỗi kiểm tra (`temperature` 0 hỏi lại y hệt sẽ ra y hệt); vẫn sai: cảnh báo `LLM_INVALID_OUTPUT`, dùng kết quả từ điển.
- Không kết nối được Ollama, hết thời gian hoặc chưa `pull` model (`LLM_MODEL_NOT_FOUND`): coi là **lỗi tạm thời** (tác vụ thử lại). Hết lượt thử thì lần cuối vẫn ghi kết quả từ điển với cảnh báo `LLM_UNAVAILABLE` thay vì `FAILED`.
- `model_versions` của phần trích xuất: `model_name = LLM_MODEL`, `version = "prompt-v1"`. Đổi prompt hoặc schema thì tăng version.

### extract/merge.py
- Kỹ năng LLM: bỏ mục dài quá 50 ký tự hoặc 5 từ (là câu, không phải tên kỹ năng) và mục không xuất hiện trong text CV sau khi chuẩn hoá (model bịa hoặc viết lại). Còn lại chuẩn hoá rồi tra `normalized_name`, sau đó `alias`. Không thấy thì thử tách mục ghép theo `/`, ngoặc, dấu phẩy ("Git/GitHub", "Python (FastAPI)"): có ít nhất một phần trong từ điển thì dùng từng phần; không thì cả mục vào `unmatchedSkills` (bỏ trùng).
- `confidence` từng kỹ năng: `BOTH` 0.95; chỉ `LLM` 0.8; chỉ `DICTIONARY` 0.75 nếu trong mục kỹ năng, 0.6 nếu ở chỗ khác.
- `confidence` của cả bản trích xuất: 0.9 khi LLM đúng ngay lần đầu, 0.8 khi phải thử lại, 0.5 khi chỉ có từ điển; có `TRUNCATED` thì nhân 0.9.
- `totalExperienceMonths` từ `experience`, bỏ khoảng có ngày không đọc được.

### tasks/parse_resume.py (UC-20)
1. Đọc `resumes` theo `resume_id`. Không có: `PermanentError`. Đã xóa mềm: bỏ qua theo hợp đồng.
2. `storage.download(storage_key)`: link có chữ ký `raw`/`authenticated`, tải bằng `requests` (timeout 30 giây). Lỗi mạng: `TransientError`.
3. `text.extract` → `dictionary.match` → `llm.extract` → `merge`.
4. Một transaction: upsert `resume_extractions`; xóa rồi thêm `resume_skills`; `parse_status = 'DONE'`; thêm tác vụ `EMBED_RESUME`; tác vụ hiện tại `SUCCEEDED`.

### tasks/embed_resume.py (UC-21)
1. Đọc bản trích xuất mới nhất và `resume_skills` (kèm tên kỹ năng). Chưa có bản trích xuất: `PermanentError`.
2. Chuỗi đầu vào: `"passage: Skills: " + tên kỹ năng (sắp theo skill_id, nối ", ") + "\n" + extracted_text`. `source_hash` = SHA-256 hex của chuỗi đó.
3. Trùng `source_hash` với `resume_embeddings` hiện có: `SUCCEEDED`, không tính lại.
4. Tính vector (`normalize_embeddings=True`). Qdrant: collection `resumes_mv{model_version_id}`, Cosine, tạo nếu chưa có; point id = UUID v5 của `resume:{resume_id}:{model_version_id}` với namespace `uuid.NAMESPACE_URL` (giai đoạn 6 dùng cùng namespace cho tin tuyển dụng); payload `resume_id`, `candidate_id`, `model_version_id`, `source_hash`.
5. Upsert `resume_embeddings` (`vector_ref` = point id), tác vụ `SUCCEEDED`.

### queue.py và main.py
- `claim()`, `succeed()`, `fail(error, permanent)`, `requeue_stale()`, `enqueue(task_type, resume_id)`.
- Vòng lặp: `requeue_stale()` → `claim()` → không có thì ngủ `POLL_INTERVAL_SECONDS` → có thì chạy task tương ứng, bắt `PermanentError`/`TransientError`/lỗi khác (coi như tạm thời).
- Khởi động: kiểm tra kết nối MySQL, Ollama, Qdrant; nạp model embedding; `model_registry.ensure()`. Ollama chưa chạy thì chỉ cảnh báo, không thoát.
- Ctrl+C: làm xong tác vụ đang chạy rồi thoát.
- Log một dòng mỗi tác vụ: id, loại, `resume_id`, kết quả, thời gian xử lý.

## Các mốc

Mỗi mốc là một nhánh và một PR. Người dùng chạy test và thử trên máy rồi merge.

| Mốc | Nhánh | Nội dung | Xong khi |
|---|---|---|---|
| M0 | `chore/project-setup` | `README`, `AGENTS.md`, `CLAUDE.md`, `.gitignore`, `requirements.txt`, `.env.example`, `docker-compose.yml`, `config.py`, `db.py`, `normalize.py` + test | `pytest` qua; kết nối được MySQL |
| M1 | `feat/text-and-dictionary` | `extract/text.py`, `extract/dictionary.py`, `scripts/try_extract.py` (chế độ chỉ từ điển) + test | Chạy `try_extract.py samples\cv.pdf` ra text và danh sách kỹ năng hợp lý |
| M2 | `feat/llm-extraction` | `schemas.py`, prompt, `llm.py`, `merge.py` + test (mock Ollama) | `try_extract.py` ra `extracted_data` đầy đủ trên 10 CV mẫu; người dùng duyệt chất lượng |
| M3 | `feat/parse-worker` | `errors.py`, `queue.py`, `storage.py`, `model_registry.py`, `tasks/parse_resume.py`, `main.py`, `scripts/enqueue.py` | Tác vụ tạo bằng `enqueue.py` → `DONE`, có dòng `resume_extractions`, `resume_skills`, có tác vụ `EMBED_RESUME` mới |
| M4 | `feat/resume-embedding` | `embed/`, `tasks/embed_resume.py` | Tác vụ `EMBED_RESUME` → điểm trong Qdrant (xem ở `http://localhost:6333/dashboard`), dòng `resume_embeddings`; chạy lại không tính lại |
| M5 | (chung với PR Java) | Chạy thử đầu cuối với backend | Tải CV qua API → worker xử lý → `GET /analysis` trả kết quả → sửa kỹ năng → `EMBED_RESUME` mới, vector cập nhật |

Thứ tự M1 → M2 trước M3 để thử chất lượng trích xuất trên file ở máy, chưa cần DB hay Cloudinary.

## Dữ liệu cần chuẩn bị

- 10 đến 20 CV mẫu trong `samples/` (không commit): PDF và DOCX, tiếng Việt và tiếng Anh, 1 cột và 2 cột, CV xuất từ TopCV/Canva, 1 đến 2 file PDF dạng ảnh. Không dùng CV thật của người khác khi chưa được đồng ý.
- Bổ sung từ điển kỹ năng qua API UC-08 (dựa vào `unmatchedSkills` sau khi chạy thử M2).

## Ngoài phạm vi

- OCR cho PDF dạng ảnh.
- Chia CV dài thành nhiều đoạn khi tính embedding.
- Embedding tin tuyển dụng (UC-26), matching và gợi ý (giai đoạn 7), đánh giá model (giai đoạn 11).
- Dockerfile cho chính service này và phần deploy.

## Câu hỏi còn mở

1. Xác nhận D9.
2. ~~Ghi vào hợp đồng model `qwen3:8b` và namespace UUID v5 của point Qdrant.~~ Đã ghi vào `ai-service-contract.md` ngày 08/12/2026.
