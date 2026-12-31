# Paper Revision Notes — IJCAI-27 (dựa trên E1–E6 & RLCD mới)

Tài liệu này liệt kê **chính xác** những mục cần cập nhật vào `ijcai27_mng_paper/` (giữ nghiêm ngặt **7 trang nội dung + 2 trang Ethics/AI/Refs**, Abstract ≤ 200 từ, `\linenumbers`, anonymous, caption dưới bảng, `0` lỗi/warning).

## 1. Abstract & Introduction (Motivation)
- **Tách bạch rõ vai trò 2 khối** thay vì gộp chung "bảo vệ Rare Novel":
  - **Volume-Normalized Mutual Graph (`MNG⁻`)**: khử bất đối xứng thể tích (giảm `Tail→Head` và tăng `Tail / uFew`).
  - **Two-Pass Room (`MNG-2p`)**: khóa neo lớp Known mà không cần giả định 50/50 (chủ yếu tăng `Old` và giảm `N→K`).
- **Sửa câu chữ về `uFew`**: bỏ mọi tuyên bố "thắng mọi baseline ở Rare Novel"; nêu thẳng `MNG-2p` thua `CW-5C` ở `uFew` (`−1.6 pp`, `5/18`) dù thắng `AvgLink-5C` (`16/18`), `SSKM` (`15/18`), `FINCH` (`12/18`) — và giải thích bằng E1 (`uFew` thưởng ảo cho over-fragmentation, ví dụ `k-means` đạt `uFew 52–59%` trên `C100-LT` dù `Tail Acc` chỉ `18–26%`).

## 2. Method (`03_method.tex`)
- Nhấn mạnh **internal volume $W_{aa}$** là thành phần cốt lõi (dẫn chiếu E4 `figD(a)`): bỏ $W_{aa}$ khiến hiệu năng **thấp hơn cả raw cosine**.
- Ghi rõ **trọng số cạnh Jaccard** chỉ đóng góp `+0.22 pp (19/34)` (E2) — là lựa chọn triển khai phụ, không phải cơ chế chính.
- Trình bày chính xác **Two-Pass Room (`MNG-2p`)**: khớp `Oracle_room_ONLY` trong vòng `0.6 pp` tới `9×` ngay cả trên host lỗi `Eq. 8` (E5C).

## 3. Experiments (`04_experiments.tex`)
- **Table 1 & Table 3 — bổ sung `RLCD Herbarium 19 (200ep, DINOv2)`:**
  - Table 1 (Macro): `HEAD 44.78±0.75`, `k-m 46.19±1.31`, `CW-5C 45.72±0.72`, `Avg-5C 48.79±0.75`, `MNG⁻ 47.27±1.27`, **`MNG-2p 49.16±0.85`** (+4.4 pp vs HEAD).
  - Table 3 (Micro / Image-Avg): ghi trung thực **`HEAD 57.15±0.35`** > `Avg-5C 55.22±0.36` > `MNG-2p 51.99±1.01` (`r_2p=1.77` ước lượng dư trên 683 lớp Herb).
- **Table 4 — khôi phục dòng `RLCD IN100-LT DINO ViT-B/16 (200ep, --difflr)`:**
  - `D_U`: `HEAD 57.71±0.28`, `Avg-5C 63.13±0.54`, **`MNG-2p 64.90±1.00`**.
  - `Test (trans.)`: `HEAD 59.18±0.40`, `Avg-5C 66.32±0.88`, **`MNG-50/50 69.39±1.69`**, `MNG-2p 64.84±1.03` (`ind. 65.44±0.72`).
- **Tóm tắt bằng chứng mới (1 bảng gọn hoặc 1 tiểu mục + đưa bảng đầy đủ sang Supplementary):**
  - **E2 (34 exact cells):** `+4.56 pp (34/34)` cho Vol-Norm trên mutual graph, `+3.44 pp (28/34)` cộng hưởng mutuality.
  - **E4 (18 cells, `figD`):** `external-only → full` (`+9.4 pp` Room Off, `+4.7 pp` Room On, `Tail→Head 24.7→16.7%`).
  - **E3 (`figC`):** `IR 1 → 240` trên pool cố định `N_DU` (`MNG-` `#1` 10/10 trên `BaCon`, `+17.8 pp` và `+23.1 pp` so với `k-means` ở `IN100/C100 IR 200/240`).
  - **E6B/E6C (`figF2`):** giải thích **epoch-1 LR shock** (`−9.6` đến `−29.1 pp` `kNN_new`) và sự tăng đơn điệu của **`compR` ($D_L/D_U$)** (`0.99 → 1.04–1.14`).
- **Supplementary:** đưa chi tiết Table A (E1), Table B (E2), Table C (E3), Table D (E4), Table E1–E3 (E5A–C), Table F1/F1b/F2 (E6A–C) + `figD`, `figE`.

## 4. Discussion & Limitations (`05_discussion_conclusion.tex`)
Ghi ngắn gọn, trung thực 4 giới hạn thật đã được đo:
1. **`uFew` vs `CW-5C`**: `MNG-2p` thua `CW-5C` `−1.6 pp` (5/18) trên `uFew`, dù thắng `Tail Acc` 8/8 ô LT (`+11.4 pp`).
2. **Global scalar `r_2p` khi `D_L` cân bằng còn `D_U` cực lệch (E3)**: trên `IN100 IR 200`, `MNG-2p` (65.4%) < `MNG-` (74.3%) do 1 tỷ lệ chung chưa phản ánh phân bố lệch từng lớp.
3. **Herbarium 19 (683 lớp) Micro Accuracy & `r_2p` ước lượng cao**: `MNG-2p` thắng Macro nhưng thua `HEAD` theo ảnh trên `RLCD 200ep` (`51.99` vs `57.15`).
4. **Epoch-1 LR shock (E6B)**: trên tập cùng miền pretrain (`IN100, C100, CUB`), LR fine-tuning mặc định phá hỏng biểu diễn DINOv2 ở ngay epoch 1, là lý do chính khiến `Frozen DINOv2 + MNG` vượt host đã train.

## 5. Checklist trước khi compile lại paper
- **E6B đã hoàn tất đủ 26/26 lượt (180 dòng, đủ 3 seed `IN100`, `C100`, `Cars`, `CUB` + 1 seed `Herb BaCon/SimGCD`)** — sẵn sàng đưa `Table F2` và `figF2` vào paper/supplementary!
- Không ghi đè file `main.pdf` hiện tại cho tới khi hoàn tất cập nhật + kiểm tra đủ `9 pages (7 + 2)`, Abstract ≤ 200 từ, 0 lỗi/warning.
