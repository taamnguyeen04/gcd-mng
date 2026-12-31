# Nhật ký sử dụng AI (AI_USAGE.md) — Đối chiếu trung thực cho mục "Use of AI" IJCAI 2027

> File này liệt kê trung thực toàn bộ các tác vụ có sự hỗ trợ của công cụ AI (Antigravity / LLM coding assistant) trong quá trình chuẩn bị bài nộp, để tác giả dùng làm cơ sở tự viết mục **Use of AI** và các ghi nhãn tại chỗ đúng quy định IJCAI 2027.

## 1. Những việc AI đã hỗ trợ
- **Mã nguồn đánh giá & thực nghiệm hậu xử lý (không sửa mã lõi `mng_group.py` hay 4 repo gốc):**
  - Viết các script chạy đánh giá cục bộ không huấn luyện lại: `mng_v3_core.py`, `run_ijcai_v3_suites.py` (Suites 1–5), `run_ijcai_v3_suites_6_7_8.py` (Suites 6–8), `run_ijcai_v3_suites_9_10.py` (Suites 9–10), `run_ijcai_v3_suite11.py` (Suite 11 độ nhạy & $\hat{C}/C$).
  - Triển khai các baseline đối chứng hậu xử lý trên cùng đặc trưng: `Sparse-AvgLink`, `GANC`, `GDL`, `GCA-Agg`, kiểm toán tràn room, và chấm `Keep-Known`.
  - Hỗ trợ chạy và giám sát các lượt huấn luyện/trích đặc trưng trên Modal và máy cục bộ trước DỪNG 1.
- **Tổng hợp thống kê, sinh bảng & hình tự động:**
  - Viết `analyze_v3_pack.py`, `generate_ijcai_tables.py` (sinh tự động toàn bộ 5 bảng chính và 16 bảng phụ lục trực tiếp từ CSV), `generate_ijcai_v3_figures.py` (xuất 6 hình vector PDF 9pt), `check_paper_numbers.py` (kiểm tra khớp từng ô số trong bảng với CSV), và `build_and_scan_anonymous_zip.py` (đóng gói và quét ẩn danh gói phụ lục).
- **Lập khung LaTeX, ghi chú & phiếu dữ kiện:**
  - Soạn `PHIEU_DU_KIEN.md` (bảng quy ước tên, danh sách số liệu trích từ CSV, mục "Không được viết" và "Phải nói thẳng") và toàn bộ các khối ghi chú `% TODO` trong `main.tex`, `sections/01..05.tex`, `tables/*.tex`, `supplementary.tex`.
  - **Tiêu đề nháp hiện tại** trong `main.tex` do AI đề xuất (được gắn nhãn `[TODO: Author Title]` để tác giả tự đặt lại trước khi nộp).

## 2. Xử lý văn bản cũ và ghi nhãn tại chỗ theo quy định IJCAI 2027
- **Văn bản cũ đã gỡ bỏ hoàn toàn:** Các đoạn văn tiếng Anh cũ do AI viết nháp trong các bản trước 31/12 đã được lưu trữ riêng ngoài bản dựng (`ijcai27_mng_paper_backup_31_12/` và `archive_old_prose_NOT_INCLUDED/`), không nạp vào PDF và không đưa vào file zip nộp. Mọi câu nối tiếng Anh ở Mục 3, lời trong Thuật toán 1 và tiêu đề đều đã đặt mốc `[TODO]` để tác giả tự viết lại.
- **Ghi nhãn tại chỗ bắt buộc:** Theo quy định IJCAI 2027, ngoài mục **Use of AI** cuối bài, tác giả cần ghi nhãn ngắn ngay tại chỗ ở: (i) Mục 4.1 (mã đánh giá và phân tích thống kê có AI hỗ trợ), (ii) chú thích các hình vẽ (script vẽ hình có AI hỗ trợ), và (iii) chỗ nhắc tới gói mã nguồn tái lập trong Phụ lục.
- **Phần do tác giả tự viết:** Toàn bộ tiêu đề cuối cùng, Tóm tắt ($\le 200$ từ), toàn bộ văn bản 5 mục chính, lời trong Thuật toán 1, chú thích mọi bảng/hình, Ethical Statement, Use of AI, và lời dẫn Phụ lục đều do tác giả tự viết từ đầu.
