# PHIẾU DỮ KIỆN (PHỤC VỤ TÂM TỰ VIẾT TÓM TẮT & BẢN THẢO IJCAI-27)

> **Quy tắc sử dụng:** Mọi con số dưới đây đều trích trực tiếp từ các file CSV trong `ket_qua_khong_train\paper_pack_v3\` (đã chạy trên máy local RTX 4050, không train thêm, không sửa `mng_group.py`, khóa công thức `MNG-2p-s`). Phiếu này chỉ cung cấp **dữ kiện đã kiểm chứng**, không viết sẵn đoạn văn tiếng Anh cho bài.
>
> **Định nghĩa bộ lọc chính (`24 hàng D_U` / `20 hàng Test_ind`):**
> - `set ∈ {in100, c100ir100, herb, cars, air, cub}` (6 tập; `herb` không có tập Test tách riêng nên `Test_ind` có 5 tập).
> - `host ∈ {BaCon, SimGCD, SelEx, RLCD, RLCD, 200 epochs}`, loại các hàng `(set != 'herb') & (host == 'RLCD, 200 epochs')`.
> - Tổng cộng: **24 tổ hợp (dataset, host)** trên `D_U` (trung bình theo 3 seed train `0, 1, 2`, mỗi lượt train trung bình 3 seed gom cụm `0, 1, 2`), và **20 tổ hợp** trên `Test_ind` (strictly inductive: toàn bộ tâm cụm khớp hoàn toàn trên `D_U` rồi gán cosin gần nhất sang `Test`).
> - Tập phát triển (`DEV_SET`, 4 hàng từng dùng khi thiết kế siêu tham số): `(air, BaCon)`, `(cars, BaCon)`, `(cub, BaCon)`, `(c100ir100, BaCon)`. Tập held-out: **20/24 hàng `D_U`** và **16/20 hàng `Test_ind`**.
> - Ghi chú thuật ngữ: `BaCon`, `SimGCD`, `SelEx`, `RLCD` là **4 host** (phương pháp huấn luyện tạo đặc trưng); **backbone** chỉ có 2 loại là `DINOv2` (chính) và `DINO ViT-B/16` (Bảng 4).

---

## PHẦN 1. NHỮNG ĐIỀU ĐƯỢC PHÉP VIẾT (KÈM SỐ, NGUỒN CSV, BỘ LỌC, ĐIỀU KIỆN)

### 1.1. Công thức khóa `MNG-2p-s` (Method)
- **Dữ kiện:** Pass 1 chạy `MNG⁻` ($R_a = +\infty$) trên đồ thị $k$-NN hai chiều trọng số Jaccard có cả thể tích nội bộ $W_{aa}$ và $5C$ micro-prototype + $K$ neo Known khóa cứng. Tập neo hợp lệ $A_{\text{val}} = \{a < K : n_{L,a} \ge 3\}$. Nếu $|A_{\text{val}}| < 5$, trả về luôn kết quả Pass 1 (`MNG⁻`). Ngược lại:
  $$r_a = \frac{\max(n^{(1)}_{U,a}, 0.5)}{n_{L,a}}, \quad \hat{r} = \max(0.1, \mathrm{med}_{a \in A_{\text{val}}}(r_a)), \quad s = 1.4826 \cdot \mathrm{MAD}(\log r_a), \quad R_a = \hat{r}\, n_{L,a}\, \max(1.5, e^{2s}) + 5.$$
  Pass 2 chỉ chạy lại vòng gộp heap trên cùng đồ thị $W$ đã lưu với trần $R_a$. Không kẹp trần trên `10` cho $\hat{r}$.
- **Nguồn:** `mng_v3_core.py` (`compute_room_from_pass1`, `run_mng_twopass_s`).
- **Điều kiện:** Khóa hằng số trước khi chạy v3; không dùng nhãn Novel hay Test.

### 1.2. Đóng góp 1 — Cổng room thích nghi độ phân tán như một mô-đun cắm thêm (`Suite 6`, bằng chứng mạnh nhất)
- **Dữ kiện (cùng 5C micro, cùng neo khóa, cùng 1 trần $R_a$ tính từ Pass 1 của `MNG⁻`):** Cắm thêm trần $R_a$ làm tăng đồng loạt cả **6/6 luật gộp** trên cả `D_U` (24 hàng) và `Test_ind` (20 hàng), đều có ý nghĩa thống kê ($p \le 1.3 \times 10^{-4}$, Wilcoxon 2 phía theo cặp):
  - `MNG`: `D_U All` `57.68 → 59.11` (**+1.42**, 22/24, $p=8.3\times 10^{-7}$); `D_U New_kp` `38.18 → 43.94` (**+5.76**); `D_U Micro` `62.27 → 63.54` (**+1.28**); `Test_ind All` `60.19 → 61.69` (**+1.50**, 20/20, $p=1.9\times 10^{-6}$); `Test_ind New_kp` `40.41 → 47.11` (**+6.70**).
  - `GANC`: `D_U All` `57.58 → 58.60` (**+1.02**, 22/24, $p=1.3\times 10^{-5}$); `D_U New_kp` `38.19 → 42.90` (**+4.71**); `Test_ind All` `59.94 → 61.16` (**+1.22**, 18/20, $p=9.5\times 10^{-6}$); `Test_ind New_kp` `39.79 → 45.50` (**+5.71**).
  - `GDL`: `D_U All` `54.45 → 56.31` (**+1.86**, 21/24, $p=4.6\times 10^{-5}$); `D_U New_kp` `31.99 → 38.55` (**+6.56**); `Test_ind All` `57.64 → 59.59` (**+1.95**, 19/20, $p=1.3\times 10^{-4}$); `Test_ind New_kp` `35.38 → 42.83` (**+7.45**).
  - `Sparse-AvgLink`: `D_U All` `53.79 → 55.65` (**+1.87**, 24/24, $p=1.2\times 10^{-7}$); `D_U New_kp` `30.53 → 37.21` (**+6.68**); `Test_ind All` `56.77 → 58.86` (**+2.08**, 20/20, $p=1.9\times 10^{-6}$); `Test_ind New_kp` `33.45 → 41.26` (**+7.80**).
  - `AvgLink-5C`: `D_U All` `53.47 → 55.50` (**+2.03**, 24/24, $p=1.2\times 10^{-7}$); `D_U New_kp` `29.80 → 37.03` (**+7.23**); `Test_ind All` `56.43 → 58.71` (**+2.28**, 20/20, $p=1.9\times 10^{-6}$); `Test_ind New_kp` `32.59 → 41.09` (**+8.50**).
  - `GCA-Agg`: `D_U All` `53.70 → 55.27` (**+1.57**, 22/24, $p=5.1\times 10^{-6}$); `D_U New_kp` `29.65 → 35.64` (**+5.99**); `Test_ind All` `57.07 → 58.94` (**+1.88**, 20/20, $p=1.9\times 10^{-6}$); `Test_ind New_kp` `32.95 → 40.19` (**+7.24**).
- **Nguồn & bộ lọc:** `suite6_room_plugin.csv`, lọc 24 hàng `D_U` và 20 hàng `Test_ind`, nhóm theo `(rule, room_mode)`.
- **Điều kiện:** Phải ghi rõ cả 6 luật đều dùng chung một trần $R_a$ ước lượng từ Pass 1 của `MNG⁻`.

### 1.3. So sánh với Nhóm A (11 baseline gốc KHÔNG dùng room của MNG)
- **Dữ kiện:**
  - Trên `D_U` (24 hàng, Macro `All`): `MNG-2p-s` thắng tốt nhất trong 11 baseline không room (`HEAD, k-means, SSKM, CW-2C, CW-5C, FINCH, AvgLink-5C-noR, Sparse-AvgLink-5C-noR, GDL-5C-noR, GCA-Agg-5C, GANC-5C-noR`) ở **18/24** hàng (held-out **14/20**), chênh trung bình **+1.11 pp** ($p=0.0126$). So riêng với `GANC-5C-noR`: thắng **21/24**, **+1.53 pp** ($p=3.7\times 10^{-5}$).
  - Trên `Test_ind` (20 hàng, Macro `All`): `MNG-2p-s` thắng tốt nhất trong 11 baseline không room ở **16/20** hàng (held-out **13/16**), chênh trung bình **+1.41 pp** ($p=0.00017$). So riêng với `GANC-5C-noR`: thắng **19/20**, **+1.75 pp** ($p=3.8\times 10^{-6}$).
- **Nguồn & bộ lọc:** `suite1_main_98runs.csv` + `suite6_room_plugin.csv` (`room_mode == 'no_room'`), lọc 24 hàng `D_U` / 20 hàng `Test_ind`.

### 1.4. So sánh với đủ 12 baseline (bao gồm cả các baseline đã được gắn room $R_a$ của MNG)
- **Hạng trung bình (trên 13 phương pháp = `MNG-2p-s` + 12 baseline, không gồm `MNG⁻` và `MNG-2p-orig`):**
  - `D_U` (24 hàng, Macro `All`): **`MNG-2p-s` hạng 1.71**, `GANC-5C` 2.58, `GDL-5C` 5.25, `CW-5C` 5.67, `AvgLink-5C-s` 5.88, `Sparse-AvgLink-5C` 6.33, `GCA-Agg-5C+R` 6.71, `CW-2C` 7.38, `SSKM` 7.92, `GCA-Agg-5C` 9.04, `k-means` 9.96, `FINCH` 10.04, `HEAD` 12.54.
  - `Test_ind` (20 hàng, Macro `All`): **`MNG-2p-s` hạng 1.45**, `GANC-5C` 2.65, `GDL-5C` 4.85, `AvgLink-5C-s` 5.75, `Sparse-AvgLink-5C` 5.85, `GCA-Agg-5C+R` 5.90, `CW-5C` 6.65, `CW-2C` 7.75, `GCA-Agg-5C` 8.70, `SSKM` 9.25, `FINCH` 10.15, `k-means` 10.55, `HEAD` 11.50.
  - `Test_ind` (20 hàng, Micro `micro_All`): **`MNG-2p-s` hạng 1.40** (`61.74` vs `GANC-5C 61.19`, thắng tốt nhất trong 12 ở **15/20**, **+0.33 pp**, $p=0.019$).
- **So cặp từng baseline (Wilcoxon có hiệu chỉnh Holm trên 12 baseline):**
  - Trên `D_U` (24 hàng, Macro `All`): `MNG-2p-s` (`59.11`) thắng có ý nghĩa thống kê ($p_{\text{Holm}} \le 0.0164$) trước **cả 12/12 baseline**:
    - vs `GANC-5C` (`58.60`): **17/24** (held-out **14/20**), **+0.51 pp** (held-out **+0.47**), $p_{\text{raw}}=p_{\text{Holm}}=0.0164$.
    - vs `GDL-5C` (`56.31`): **23/24**, **+2.80 pp**, $p_{\text{Holm}}=1.4\times 10^{-6}$.
    - vs `Sparse-AvgLink-5C` (`55.65`): **22/24**, **+3.45 pp**, $p_{\text{Holm}}=3.0\times 10^{-6}$.
    - vs `AvgLink-5C-s` (`55.50`): **22/24**, **+3.60 pp**, $p_{\text{Holm}}=3.0\times 10^{-6}$.
    - vs `CW-5C` (`55.38`): **21/24**, **+3.72 pp**, $p_{\text{Holm}}=7.3\times 10^{-5}$.
    - vs `GCA-Agg-5C+R` (`55.27`) & `GCA-Agg-5C` (`53.70`): **24/24**, **+3.84** & **+5.41 pp**, $p_{\text{Holm}}=1.4\times 10^{-6}$.
    - vs `SSKM` (`53.82`), `k-means` (`51.44`), `FINCH` (`50.77`), `HEAD` (`36.24`): **24/24**, **+5.28 đến +22.87 pp**, $p_{\text{Holm}}=1.4\times 10^{-6}$.
  - Trên `Test_ind` (20 hàng, Macro `All`): `MNG-2p-s` (`61.69`) thắng có ý nghĩa thống kê ($p_{\text{Holm}} \le 0.00059$) trước **cả 12/12 baseline**:
    - vs `GANC-5C` (`61.16`): **17/20** (held-out **14/16**), **+0.53 pp** (held-out **+0.59**), $p_{\text{raw}}=p_{\text{Holm}}=0.00059$.
    - vs `GDL-5C` (`59.59`), `GCA-Agg-5C+R` (`58.94`), `Sparse-AvgLink-5C` (`58.86`), `GCA-Agg-5C` (`57.07`), `SSKM` (`56.05`), `k-means` (`53.83`), `FINCH` (`53.68`), `HEAD` (`39.91`): **20/20**, **+2.10 đến +21.78 pp**, $p_{\text{Holm}} \le 2.3\times 10^{-5}$.
    - vs `AvgLink-5C-s` (`58.71`): **18/20**, **+2.98 pp**; vs `CW-5C` (`57.51`): **17/20**, **+4.18 pp**, $p_{\text{Holm}}=5.7\times 10^{-5}$.
  - So với **tốt nhất từng hàng trong 12 baseline**: `D_U` **13/24** (held-out **10/20**), **+0.09 pp** ($p=0.47$, không có ý nghĩa khi gom max cả 12); `Test_ind` **14/20** (held-out **12/16**), **+0.33 pp** ($p=0.030$).
  - So với **tốt nhất từng hàng trong 7 baseline kinh điển+5C (dùng `AvgLink-5C-s`)**: `D_U` **19/24** (**+1.88 pp**, $p=0.00043$); `Test_ind` **16/20** (**+1.82 pp**, $p=0.00021$). *(Xem mục Phải nói thẳng về biến thể `AvgLink-5C-50`.)*
- **Nguồn & bộ lọc:** `suite1_main_98runs.csv`, 24 hàng `D_U` và 20 hàng `Test_ind` (mục 0, 1A, 1B, 1D, 1E trong `SUMMARY_V3.md`).

### 1.5. Đánh giá bảo toàn danh tính lớp Known (`Keep-Known`: `All_kp`, `Old_kp`, `New_kp`)
- **Dữ kiện (so trên 8 baseline bảo toàn ID Known `0..K-1`; ghi `n/a` cho `k-means, CW-2C, CW-5C, FINCH`):**
  - `D_U` (24 hàng): `MNG-2p-s` đạt **`All_kp = 57.76`**, **`New_kp = 43.94`**, hạng trung bình **1.29/9**, thắng tốt nhất trong 8 baseline bảo toàn ID ở **17/24** hàng (**+0.31 pp**, $p=0.046$), thắng `GANC-5C` (`57.18`) ở **19/24** (**+0.58 pp**, $p_{\text{Holm}}=0.0012$), thắng `GDL-5C` (`54.89`), `Sparse-AvgLink-5C` (`54.27`), `GCA-Agg-5C+R` (`54.10`), `SSKM` (`52.30`) ở **24/24** (**+2.86 đến +5.46 pp**).
  - `Test_ind` (20 hàng): `MNG-2p-s` đạt **`All_kp = 60.75`**, **`New_kp = 47.11`**, hạng trung bình **1.20/9**, thắng tốt nhất trong 8 baseline bảo toàn ID ở **16/20** hàng (**+0.39 pp**, $p=0.0083$), thắng `GANC-5C` (`60.12`) ở **17/20** (**+0.63 pp**, $p_{\text{Holm}}=0.00048$).
  - Trên `Test_ind`, `MNG-2p-s` cũng đạt `uFew = 36.08` (cao hơn `CW-5C 35.91` và `GANC-5C 35.38`; trên `D_U`, `uFew = 33.58` ngang bằng `CW-5C 33.58` và sát `GANC-5C 33.81`).
- **Nguồn & bộ lọc:** `suite1_main_98runs.csv`, cột `All_kp, Old_kp, New_kp, uFew` (mục 0, 1C, 1F trong `SUMMARY_V3.md`).

### 1.6. Kiểm toán tràn room và bước gán lại tâm cosin gần nhất (trả lời trực tiếp Phản biện 2)
- **Dữ kiện (trung bình trên 24 hàng `D_U` của `MNG-2p-s`):**
  - Bước gán lại tâm cosin chỉ thay đổi **7.04%** nhãn (`1.47%` trên CUB đến `16.46%` trên Herbarium).
  - Gán lại làm **tăng độ chính xác**: `Pre All 57.58 → Post All 59.11` (**+1.53 pp**); `Pre All_kp 56.03 → Post All_kp 57.76` (**+1.73 pp**).
  - Tỷ lệ nhiễm Novel vào các cụm Known gần như giữ nguyên: **29.87% → 30.20%** (giảm nhẹ trên Air/Cars/CUB/Herb, tăng nhẹ trên C100/IN100).
  - Chỉ **3.3%** số neo Known vượt quá ngưỡng danh nghĩa $R_a$ sau gán lại (so với **1.1%** trước gán lại; tỷ lệ vượt trung bình ở nhóm neo tràn là **1.34×**).
- **Nguồn & bộ lọc:** `suite1_main_98runs.csv`, `split == 'D_U' & method == 'MNG-2p-s'`, 24 hàng (mục 1G trong `SUMMARY_V3.md`).

### 1.7. Ablation thống nhất 1 giao thức duy nhất (`Suite 2`, Bảng 5)
- **Dữ kiện (54 lượt chạy `BaCon/SimGCD/SelEx` × 6 tập × 3 seed, chấm bằng giao thức mặc định `MNG-2p-s` trên cả `D_U` và `Test_ind`, chia nhóm đúng `High-IR = {IN100, C100, Herb}` và `FG = {Cars, Air, CUB}`):**
  - Chuẩn `MNG-2p-s`: `D_U High-IR = 61.37`, `D_U FG = 56.32`, `Test_ind High-IR = 69.70`, `Test_ind FG = 55.81`.
  - Bỏ `-InternalVol` ($W_{aa}$): **`-7.12` (D_U High-IR) / `-5.09` (D_U FG)** | **`-5.69` / `-4.89`** (`Test_ind`).
  - Bỏ `-Anchors&Room`: **`-6.61` / `-4.49`** (`D_U`) | **`-7.04` / `-5.32`** (`Test_ind`).
  - Bỏ `-VolRatio` (dùng $W_{ab}$ thô): **`-5.50` / `-4.32`** (`D_U`) | **`-2.74` / `-3.60`** (`Test_ind`).
  - Bỏ `-MultiProto` ($C$ thay vì $5C$): **`-3.35` / `-2.73`** (`D_U`) | **`-2.98` / `-2.73`** (`Test_ind`).
  - Bỏ `-RoomOnly` (`MNG⁻`): **`-2.13` / `-0.60`** (`D_U`) | **`-2.80` / `-0.51`** (`Test_ind`).
  - Bỏ `-Jaccard` (trọng số đơn vị): **`-0.42` / `-0.35`** (`D_U`) | **`-0.07` / `-0.39`** (`Test_ind`).
- **Nguồn & bộ lọc:** `suite2_unified_ablation.csv`, lọc theo `(variant, split, regime)` (mục 2 trong `SUMMARY_V3.md`).

### 1.8. Kiểm tra lệch tỷ lệ nhãn `0.33×..18×` (`Suite 4`) và quét lệch hình dạng `IR = 1..200` (`Suite 3`)
- **Stress-test `18×` (5% nhãn Known, bỏ trần clip 10) & CUB ít nhãn (`Suite 4`):**
  - Tại `18×`: `MNG-2p-s` cứu sụp đổ so với bản cũ `MNG-2p-orig` (bị clip 10): `IN100 BaCon` `61.4 → 77.7` (**+16.3 pp**), `IN100 SelEx` `58.5 → 75.4` (**+16.9 pp**), `C100 BaCon` `62.6 → 75.1` (**+12.5 pp**), `C100 SimGCD` `64.2 → 69.0` (**+4.8 pp**).
  - `CUB BaCon 18×` (`|A_val| = 0 < 5`): quy tắc fallback tự quay về `MNG⁻` đạt **65.1%** (so với `50/50 58.8%`).
- **Quét lệch phân bố `IR ≥ 10` (`Suite 3`, 16 ô, `D_L` cân bằng / `D_U` lệch):**
  - Bản cũ `MNG-2p-orig` thua **0/16** (**-7.33 pp**); `MNG-2p-s` nhảy lên **9/16** (**-0.05 pp** so với tốt nhất trong tất cả 7 baseline).
  - So riêng với `GANC-5C` (cùng đồ thị & room): `MNG-2p-s` thắng **16/16 ô**, chênh trung bình **+4.00 pp**.
  - So riêng với `AvgLink-5C-s`: `MNG-2p-s` thắng **10/16 ô**, chênh trung bình **+1.13 pp**. *(Xem mục Phải nói thẳng về `IN100 frozen IR ≥ 50`.)*
- **Nguồn & bộ lọc:** `suite3_e3_fair_ir_sweep.csv` (`target_ir >= 10`), `suite4_stress_033_to_18x.csv` (mục 3 và 4 trong `SUMMARY_V3.md`).

### 1.9. Herbarium 19 (200 epoch), DINO ViT-B/16 (Bảng 4, `Suite 7`), DINOv2 đóng băng và Thời gian chạy (`Suite 5`)
- **Herbarium 19 (200ep, `D_U`):**
  - `BaCon 200ep`: `MNG-2p-s` đạt **54.68 ± 0.39** Macro / **59.18 ± 0.35** Micro (`All_kp 54.66`), vượt `GANC-5C` (**+4.47 pp Micro**: `59.18 vs 54.71`), `CW-5C` (`55.34 Micro`), `HEAD` (`47.09 Micro`).
  - `SimGCD 200ep`: `MNG-2p-s` đạt **51.14 ± 0.37** Macro / **55.32 ± 0.22** Micro (cao hơn `HEAD` về Macro `51.14 vs 44.84`, thấp hơn `HEAD 57.92` & `AvgLink-5C-s 58.34` về Micro).
  - `RLCD 200ep`: xem mục Phải nói thẳng (`47.67` Macro / `50.66` Micro).
- **Bảng 4 — DINO ViT-B/16 (`Suite 7` + `Suite 1`, dùng mặc định `MNG-2p-s`, KHÔNG cờ `balanced=True`):**
  - `Test_trans` (đủ 15 phương pháp): `MNG-2p-s` đứng đầu **4/6 hàng** (`C100 BaCon 100ep`: **67.59** vs `GANC 66.96`, `CW-2C 64.13`; `C100 BaCon 200ep`: **69.40** vs `GANC 68.31`, `CW-2C 67.17`; `C100 RLCD`: **55.69** vs `SSKM 54.54`, `GANC 54.25`; `IN100 RLCD dlr`: **67.24** vs `GANC 66.58`, `GDL 64.15`). Hai hàng còn lại: xem mục Phải nói thẳng (`GANC` và `CW-2C` nhỉnh hơn `0.10` và `0.44` điểm trên `IN100 BaCon`).
  - `Test_ind`: `MNG-2p-s` đứng đầu `C100 BaCon 100ep` (`59.86`), `C100 BaCon 200ep` (`63.46`), `IN100 BaCon 100ep` (`77.18`), `IN100 RLCD dlr` (`65.87`), và sát nhất ở `C100 RLCD` (`53.26` vs `GDL 53.92`) & `IN100 BaCon 200ep` (`75.73` vs `SpAvg 75.87`).
- **DINOv2 đóng băng (6 tập, `D_U` Macro `All`):** `MNG-2p-s` trung bình cao nhất **52.08%** (so với `GANC-5C 50.43`, `GDL-5C 50.25`, `AvgLink-5C-s 48.44`, `SSKM 46.68`, `CW-5C 45.80`, `k-means 40.38`). Khi không room (`Suite 6`), `MNG⁻` đạt **50.80%** vượt `GANC-5C-noR 48.52%` (**+2.28 pp**).
- **Thời gian chạy và bộ nhớ (`Suite 5`, RTX 4050 + CPU):**
  - Khoảng tổng thời gian của `MNG-2p-s`: **0.95 giây** (`CUB`, $N_u=1698, C=200$, `28 MB RAM / 36 MB VRAM`) đến **12.19 giây** (`Herbarium 19`, $N_u=25356, C=683$, `367 MB RAM / 1.18 GB VRAM`).
  - `C100-LT`: **1.19 s** (`99 MB RAM / 342 MB VRAM`); `IN100-LT`: **1.12 s** (`130 MB RAM / 425 MB VRAM`).
  - Thời gian gộp riêng Pass 1 + Pass 2 trên Herbarium là `2.11 + 2.22 = 4.33 s`; phần lớn thời gian nằm ở gom $5C$ micro (`5.61 s`) và dựng đồ thị (`1.70 s`). `MNG-2p-s` chậm hơn `SSKM` (`0.68 s`), `k-means` (`1.58 s`), `CW-5C` (`8.68 s`), `AvgLink-5C-s` (`7.94 s`), tương đương `GANC-5C` (`10.88 s`) và nhanh hơn `GDL-5C` (`13.36 s`).
- **Nguồn & bộ lọc:** `suite1_main_98runs.csv`, `suite5_runtime_memory.csv`, `suite6_room_plugin.csv`, `suite7_table4_dino_trans.csv`.

---

## PHẦN 2. KHÔNG ĐƯỢC VIẾT (CÁC CÂU / SỐ SAI ĐÃ BỊ BÁC BỎ)

- **KHÔNG** viết `MNG-2p-s` đạt `58.63` trên 24 hàng `D_U` hay `New_kp 37.90 → 43.41 (+5.5)` — đó là số lẫn 26 hàng (kèm BaCon/SimGCD 200ep Herbarium). Số đúng của 24 hàng là **`59.11`** và **`38.18 → 43.94 (+5.76)`**.
- **KHÔNG** viết "thắng toàn bộ 6/6 hàng DINO `Test_trans`" — trên `IN100 BaCon 100ep` thì `GANC-5C (80.43)` > `MNG-2p-s (80.33)`, còn trên `IN100 BaCon 200ep` thì `CW-2C (81.95)` > `MNG-2p-s (81.51)`.
- **KHÔNG** ghi công cho room trên DINO `Test_trans` — trên 6 hàng đó `MNG-2p-s − MNG⁻` chỉ từ `-0.12` đến `+0.42 pp` (room mở rộng và gần như không tác động).
- **KHÔNG** viết `E3 IR ≥ 10` là `+0.06 pp` so với mọi baseline — tính đủ `GANC` và `Sparse-AvgLink` là **9/16 ô, `-0.05 pp`**.
- **KHÔNG** viết thời gian chạy là `1.1–12.2 s` — phải là **`0.95–12.19 s`** (hay `0.9–12.2 s`) vì CUB là `0.95 s`.
- **KHÔNG** viết `19/24` là thắng "best of all baselines" khi bảng có 12 baseline — phải tách rõ: so với 7 baseline kinh điển+5C (dùng `AvgLink-5C-s`) là `19/24 (+1.88)`, so với 11 baseline không room (Nhóm A) là `18/24 (+1.11)`, còn so với cả 12 baseline (gồm các baseline đã gắn room của ta) là `13/24 (+0.09)` trên `D_U` và `14/20 (+0.33)` trên `Test_ind`.
- **KHÔNG** gọi `D_U` là "transductive splits" gộp chung với `Test_trans`, và **KHÔNG** gọi `BaCon / SimGCD / SelEx / RLCD` là "four GCD backbones" (đó là 4 **host**; backbone là `DINOv2` và `DINO ViT-B/16`).
- **KHÔNG** giữ lại bất kỳ lỗi cũ nào từ bản thảo trước:
  - Không viết `"12× faster"` (bỏ hoàn toàn).
  - Không viết `W_aa` cứu `"+9.4 pp"` (thay bằng Suite 2: `-7.12` High-IR / `-5.09` FG trên `D_U`, `-5.69 / -4.89` trên `Test_ind`).
  - Không viết `"never recovering to ep 0"` (C100 BaCon hồi phục `69.4 → 46.8 → 71.1`) và không viết cú sốc epoch-1 `"explaining"` kết quả DINOv2 đóng băng (đưa sang phụ lục như một quan sát).
  - Không viết `"synergy (34/34 wins)"` (`34/34` là chuẩn hóa thể tích; cộng hưởng là `28/34`).
  - Không viết `"assumption-free"`, `"completely"`, `"load-bearing"`, `"isolates five causal facts"`, `"verified by E1–E6B"`, hay để lại mã nội bộ `E1–E6B`.
  - Không viết `"82.7%, trailed by Frozen AvgLink-5C 84.9%"` (ngược nghĩa) hay `"hơn HEAD 65.9 vs 64.3"` (`64.3` là `AvgLink-5C`, `HEAD` là `59.2`).
  - Không mô tả GCA là phương pháp hậu xử lý gộp phân cấp đơn thuần (GCA gốc có huấn luyện đầu gộp trên phân cụm mịn kiểu SCAN, dùng số cạnh thô + nhãn, và chỉ thử trên dữ liệu cân bằng).
  - Không để câu `"Class-adaptive room remains open"` trong Discussion (đã xử lý bằng $e^{2s}$).

---

## PHẦN 3. PHẢI NÓI THẲNG TRONG BÀI (GIỚI HẠN & KẾT QUẢ BẤT LỢI)

1. **Khoảng cách hẹp với `GANC-5C` trong cùng khung:** Khi đặt luật $\Delta\mathrm{NAssoc}$ của GANC vào cùng khung 5C + đồ thị $W$ có $W_{aa}$ + khóa neo + room $R_a$, `GANC-5C` chỉ kém `MNG-2p-s` trung bình **0.51 pp** trên `D_U` (17/24, $p=0.016$) và **0.53 pp** trên `Test_ind` (17/20, $p=0.00059$), thậm chí nhỉnh hơn nhẹ trên **CUB (-0.12 pp `D_U`, -0.08 pp `Test_ind`)** và **Herbarium (-0.42 pp `D_U`)**. Ngoài ra, khi **bỏ room** (`Suite 6`), `MNG⁻` và `GANC-5C-noR` gần như hòa trên `D_U` (`57.68 vs 57.58`, `+0.11 pp`, $p=0.46$) và chỉ hơn nhẹ trên `Test_ind` (`60.19 vs 59.94`, `+0.25 pp`, $p=0.076$). Lợi thế rõ rệt của luật MNG so với GANC thể hiện khi đi cùng cổng room, trên đặc trưng đóng băng (`+2.28 pp` không room / `+1.65 pp` có room), trên Herbarium 200ep Micro (`+4.47 pp`), và đặc biệt khi `D_U` lệch mạnh so với `D_L` (`Suite 3`, `IR ≥ 10`: thắng **16/16 ô**, **+4.00 pp**).
2. **Độ chính xác trung bình theo ảnh (`micro_All`) trên `D_U`:** `MNG-2p-s` có trung bình 24 hàng cao nhất (**63.54%** vs `GDL-5C 62.62%`, `GANC-5C 62.46%`, `GCA-Agg-5C+R 61.82%`), nhưng chỉ đứng đầu so với cả 12 baseline ở **9/24 hàng** (trung bình so với max 12 baseline là `-1.43 pp`, hạng trung bình `4.25`). Đáng chú ý, `GCA-Agg-5C+R` cao hơn `MNG-2p-s` tới **+5.33 pp** trên `IN100 BaCon` (`84.38 vs 79.05`) và **+8.27 pp** trên `IN100 SelEx` (`81.30 vs 73.03`) vì gộp mạnh các lớp đầu có nhiều ảnh (đổi lại `GCA-Agg-5C+R` thua nặng về Macro `All` và `New`).
3. **Herbarium 19 `RLCD 200 epoch` (theo ảnh):** `MNG-2p-s` chỉ đạt **50.66%** Micro (và `47.67%` Macro), thấp hơn rõ rệt so với `HEAD` (**57.15%** Micro), `FINCH` (**56.08%** Micro), `GCA-Agg-5C` (**54.83%** Micro) và `AvgLink-5C-s` (**53.50%** Micro) trên cùng đặc trưng này.
4. **Hiệu ứng thật của room trên `New` (Hungarian) vs `New_kp` (Keep-Known):** Trên 24 hàng `D_U`, với cách chấm **Hungarian**, thêm room (`MNG⁻ → MNG-2p-s`) **không làm tăng `New`** (`51.88 → 51.74`, `-0.15 pp`), mà tăng chủ yếu ở **`Old` (`62.84 → 65.58`, `+2.74 pp`)**. Ngược lại, với cách chấm bảo toàn danh tính Known (**`Keep-Known`**), room tăng mạnh **`New_kp` (`38.18 → 43.94`, `+5.76 pp`)** trong khi `Old_kp` gần như giữ nguyên (`69.90 → 69.39`, `-0.51 pp`). Trên `Test_ind` (20 hàng), room tăng cả hai: Hungarian `New` `+1.97 pp` (`49.90 → 51.86`) và `New_kp` `+6.70 pp` (`40.41 → 47.11`). Phải trình bày cả hai cách chấm.
5. **Cái giá của hệ số phân tán $e^{2s}$ so với bản `1.5×` cũ:** Trên phân bố chuẩn (`D_L` và `D_U` cùng tỷ lệ 50/50), `MNG-2p-s` thấp hơn `MNG-2p-orig` trung bình **`-0.89 pp`** trên `D_U` (`59.11 vs 59.99`, chỉ thắng `1/24`) và **`-0.63 pp`** trên `Test_ind` (`61.69 vs 62.32`, thắng `3/20`). Tương tự, ở `Suite 8`, `AvgLink-5C-50` (dùng tiên nghiệm 50/50 `1.5×`) cao hơn `AvgLink-5C-s` **`+1.29 pp`** trên `D_U` (`56.79 vs 55.50`) và **`+0.67 pp`** trên `Test_ind` (`59.38 vs 58.71`); nếu cho `AvgLink-5C` dùng bản mạnh nhất mỗi hàng trong khi `MNG-2p-s` không dùng tiên nghiệm 50/50 thì tỷ lệ thắng 7 baseline giảm từ `19/24 (+1.88)` xuống `12/24 (+1.05)` trên `D_U` (`13/20 +1.19` trên `Test_ind`). Đây là đánh đổi trực tiếp để tránh sụp đổ khi `D_L` và `D_U` lệch tỷ lệ hoặc lệch hình dạng phân bố.
6. **Tính hậu nghiệm (post-hoc) khi sửa công thức room:** Công thức có $e^{2s}$ và bỏ kẹp trần 10 được chỉnh sau khi quan sát lỗi sụp đổ của bản `1.5×` trên các tập kiểm thử hiện có (E3 và stress-test `18×`), chứ không phải đề xuất mù từ đầu; cần nói rõ điểm này trong phần hạn chế.
7. **Cơ chế khi `D_U` lệch mạnh so với `D_L` (`Suite 3`, `IR ≥ 10` và Bảng 4 `Test_trans`):** Khi độ phân tán $s$ lớn, trần $R_a$ tự nới rộng và `MNG-2p-s` quay về rất gần `MNG⁻` (chênh trung bình **`-0.05 pp`** trên 16 ô `Suite 3 IR ≥ 10`, và từ `-0.12` đến `+0.42 pp` trên 6 hàng DINO `Test_trans`). Lợi ích ở chế độ này là **không bị trần sai phá hỏng** như bản `1.5×` cũ (`-7.33 pp`), chứ không phải room chủ động tăng điểm. Ngoài ra trên `IN100 frozen IR ≥ 50`, `MNG-2p-s` thua `AvgLink-5C-s` từ **`4.30` đến `6.29 pp`**.
8. **DINOv2 đóng băng trên `IN100-LT` và `C100-LT` (`Suite 1`):** Trên đặc trưng DINOv2 đóng băng của `IN100-LT`, `AvgLink-5C-s` (**84.91%**) và `GDL-5C` (**83.66%**) đều cao hơn `MNG-2p-s` (**82.65%**); trên `C100-LT` đóng băng, `GDL-5C` (**74.42%**) cao hơn `MNG-2p-s` (**73.28%**).
9. **Bảng 4 DINO `Test_trans` (`Suite 7`):** Trên `IN100 BaCon 200ep` (authors' settings), `CW-2C` đạt **81.95%** cao hơn `MNG-2p-s` (**81.51%**); trên `IN100 BaCon 100ep` (3 seed), `GANC-5C` (**80.43%**) và `CW-2C` (**80.38%**) ngang/nhỉnh hơn `MNG-2p-s` (**80.33%**).
10. **Tỷ lệ lớp Novel hiếm (`uFew`):** Trên `D_U` (24 hàng), `MNG-2p-s` đạt `33.58%`, ngang `CW-5C` (`33.58%`) và kém nhẹ `GANC-5C` (`33.81%`) và `MNG⁻` (`33.89%`); trên `Test_ind` (20 hàng), `MNG-2p-s` (`36.08%`) nhỉnh hơn `CW-5C` (`35.91%`) và `GANC-5C` (`35.38%`) nhưng vẫn thấp hơn `MNG⁻` (`36.64%`).
