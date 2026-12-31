# Nhật ký sử dụng AI (AI_USAGE.md) — Đối chiếu trung thực cho mục "Use of AI" IJCAI 2027

> File này liệt kê trung thực toàn bộ các tác vụ có sự hỗ trợ của công cụ AI (Antigravity / LLM coding assistant) trong quá trình chuẩn bị bài nộp, để tác giả (Tâm) dùng làm cơ sở tự viết mục **Use of AI** đúng quy định của IJCAI 2027.

## 1. Những việc AI đã hỗ trợ (mã nguồn, thực nghiệm, bảng, hình, kiểm tra)
- **Mã nguồn đánh giá & thực nghiệm hậu xử lý (không sửa mã lõi `mng_group.py` hay 4 repo gốc):**
  - Viết các script chạy đánh giá cục bộ không huấn luyện lại: `mng_v3_core.py`, `run_ijcai_v3_suites.py` (Suites 1–5), `run_ijcai_v3_suites_6_7_8.py` (Suites 6–8), `run_ijcai_v3_suites_9_10.py` (Suites 9–10).
  - Triển khai các baseline đối chứng hậu xử lý trên cùng đặc trưng: `Sparse-AvgLink-5C`, `GANC-5C` (theo Tabatabaei et al., 2011), `GDL-5C` (theo Zhang et al., 2012), `GCA-Agg-5C` (theo ma trận liên kết trong mã nguồn chính thức GCA, Otholt et al., 2024), kiểm toán tràn room, và chấm `Keep-Known`.
  - Hỗ trợ chạy và giám sát các lượt huấn luyện/trích đặc trưng trên Modal và máy cục bộ trước DỪNG 1 (nhật ký đầy đủ trong `mng_validation_campaign/` và `ket_qua_khong_train/paper_pack_v3/`).
- **Tổng hợp thống kê, sinh bảng & hình tự động:**
  - Viết `analyze_v3_pack.py` tính hạng trung bình, kiểm định Wilcoxon có hiệu chỉnh Holm, và bảng tổng hợp `SUMMARY_V3.md`.
  - Viết `generate_ijcai_tables.py` sinh tự động 5 bảng chính (`tab1`–`tab5`) và 10 bảng phụ lục (`tabS1`–`tabS10`) trực tiếp từ CSV v3 (không gõ tay số).
  - Viết `generate_ijcai_v3_figures.py` xuất 5 hình vector PDF (`fig1`, `fig2`, `figS1`, `figS2`, `figS3`) ở cỡ chữ 9pt, phân biệt được khi in đen trắng.
  - Viết `check_paper_numbers.py` đối chiếu tự động toàn bộ các ô số trong bảng với CSV gốc (sai số $\le 0.05$) và kiểm tra quy định mẫu IJCAI-27, cùng script quét ẩn danh file zip nộp phụ lục.
- **Lập khung LaTeX & phiếu dữ kiện:**
  - Dựng khung `main.tex`, `sections/01..05.tex`, `supplementary.tex` chứa công thức toán, Thuật toán 1, lệnh nạp bảng/hình và các khối `% TAM VIẾT:` kèm dữ kiện tiếng Việt từ `PHIEU_DU_KIEN.md`.

## 2. Xử lý phần văn bản cũ do AI viết trong các bản nháp trước (30–31/12)
- Trong các bản nháp cũ trước Giai đoạn 2 (đã được sao lưu tại `ijcai27_mng_paper_backup_31_12/` và `archive_old_prose_NOT_INCLUDED/`, **không nạp vào bản dựng `main.pdf` hay `supplementary.pdf` và không đưa vào file zip nộp**), AI từng soạn nháp phần Tóm tắt và các đoạn văn bản tiếng Anh ở `sections/01..05.tex` và chú thích bảng/hình.
- **Tình trạng hiện tại (từ DỪNG 2 trở đi):** Toàn bộ văn bản tiếng Anh cũ do AI viết đã được **gỡ bỏ hoàn toàn** khỏi `main.tex`, `sections/01..05.tex`, `tables/tab*.tex` và `supplementary.tex`, thay bằng các khung `% TAM VIẾT:`.
- **Phần do tác giả (Tâm) tự viết:** Toàn bộ phần Tóm tắt ($\le 200$ từ), 5 mục văn bản chính (Introduction, Related Work, Method prose, Experiments analysis, Discussion/Limitations/Conclusion), toàn bộ chú thích bảng/hình, Ethical Statement, Use of AI, và phần lời dẫn Phụ lục đều do tác giả tự viết từ đầu dựa trên `PHIEU_DU_KIEN.md`. Theo quy định IJCAI 2027, nếu cần dùng AI ở giai đoạn hoàn thiện cuối cùng, chỉ dùng để rà lỗi ngữ pháp / trau chuốt câu chữ mà tác giả đã tự viết, và ghi rõ trong mục **Use of AI** kèm gắn nhãn tại chỗ cho phần thí nghiệm/phân tích có AI hỗ trợ.
