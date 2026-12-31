# PHIẾU DỮ KIỆN (PHỤC VỤ TÂM TỰ VIẾT TÓM TẮT & BẢN THẢO IJCAI-27)

> **Quy tắc sử dụng:** Mọi con số dưới đây đều trích trực tiếp từ các file CSV trong `ket_qua_khong_train\paper_pack_v3\` (`suite1` đến `suite10`, chạy trên RTX 4050, không train thêm, không sửa `mng_group.py`, khóa công thức `MNG-2p-s`). Phiếu này chỉ cung cấp **dữ kiện đã kiểm chứng**, không viết sẵn đoạn văn tiếng Anh cho bài.
>
> **Định nghĩa bộ lọc chính (`24 hàng D_U` / `20 hàng Test_ind`, tổng 78 lượt train):**
> - `set ∈ {in100, c100ir100, herb, cars, air, cub}` (6 tập; `herb` không có tập Test tách riêng nên `Test_ind` có 5 tập).
> - `host ∈ {BaCon, SimGCD, SelEx, RLCD, RLCD, 200 epochs}`, loại các hàng `(set != 'herb') & (host == 'RLCD, 200 epochs')`.
> - Số seed huấn luyện: **`BaCon` trên `Cars`, `Aircraft`, `CUB` có 5 seed train (`0..4`)**; **21 hàng còn lại mỗi hàng có 3 seed train (`0..2`)**. Mỗi lượt train được chấm trung bình qua 3 seed gom cụm (`0, 1, 2`). Tổng cộng: **78 lượt train** → **24 hàng `D_U`** và **20 hàng `Test_ind`** (strictly inductive: toàn bộ tâm cụm khớp hoàn toàn trên `D_U` rồi gán cosin gần nhất sang `Test`).
> - Tập phát triển (`DEV_SET`, 4 hàng): `(air, BaCon)`, `(cars, BaCon)`, `(cub, BaCon)`, `(c100ir100, BaCon)`. Tập held-out: **20/24 hàng `D_U`** và **16/20 hàng `Test_ind`**.
> - Thuật ngữ: `BaCon`, `SimGCD`, `SelEx`, `RLCD` là **4 host**; **backbone** chỉ có 2 loại là `DINOv2` (chính) và `DINO ViT-B/16` (Bảng 4).
> - **Lưu ý quan trọng về mọi p-value trong phiếu:** Các hàng chia sẻ cùng một tập dữ liệu có tương quan với nhau (không độc lập hoàn toàn). Vì vậy mọi kiểm định Wilcoxon trên 24 hàng `D_U` hoặc 20 hàng `Test_ind` chỉ mang tính chỉ báo ghép cặp ở mức cấu hình; luôn phải đọc kèm bảng tổng hợp theo **cấp tập dữ liệu (6/6 tập `D_U`, 5/5 tập `Test_ind`)**.
- **Lưu ý về `HEAD` trên `SelEx` (`n/a`):** `SelEx` là phương pháp học biểu diễn phân cấp không có đầu phân loại tuyến tính (file đặc trưng `.npz` lưu mảng `logits_du` toàn số `0.0`, khiến `argmax` luôn chọn lớp `0` và cho `All = 1/C`: `1.0%` trên IN100/C100/Air, `0.5%` trên Cars/CUB, `0.1%` trên Herb). Do đó `HEAD` của `SelEx` được ghi **`n/a`** ở mọi bảng; trung bình và kiểm định của `HEAD` chỉ tính trên **18 hàng `D_U`** và **15 hàng `Test_ind`** có đầu phân loại thật (`BaCon, SimGCD, RLCD`).

---

## PHẦN 1. NHỮNG ĐIỀU ĐƯỢC PHÉP VIẾT (KÈM SỐ, NGUỒN CSV, BỘ LỌC, ĐIỀU KIỆN)

### 1.1. Công thức khóa `MNG-2p-s` (Method)
- **Dữ kiện:** Pass 1 chạy `MNG⁻` ($R_a = +\infty$) trên đồ thị $k$-NN hai chiều trọng số Jaccard có cả thể tích nội bộ $W_{aa}$ và $5C$ micro-prototype + $K$ neo Known khóa cứng. Tập neo hợp lệ $A_{\text{val}} = \{a < K : n_{L,a} \ge 3\}$. Nếu $|A_{\text{val}}| < 5$, trả về luôn kết quả Pass 1 (`MNG⁻`). Ngược lại:
  $$r_a = \frac{\max(n^{(1)}_{U,a}, 0.5)}{n_{L,a}}, \quad \hat{r} = \max(0.1, \mathrm{med}_{a \in A_{\text{val}}}(r_a)), \quad s = 1.4826 \cdot \mathrm{MAD}(\log r_a), \quad R_a = \hat{r}\, n_{L,a}\, \max(1.5, e^{2s}) + 5.$$
  Pass 2 chỉ chạy lại vòng gộp heap trên cùng đồ thị $W$ đã lưu với trần $R_a$. Không kẹp trần trên `10` cho $\hat{r}$.
- **Nguồn:** `mng_v3_core.py` (`compute_room_from_pass1`, `run_mng_twopass_s`).
- **Điều kiện (nói trung thực, thống nhất với Mục 4.1 và Mục 3.6):** Thuật toán **không đọc nhãn của `D_U` hay `Test` khi chạy suy luận**. Tuy nhiên, 4 hằng số gốc được chọn trên 7 lượt phát triển bằng độ chính xác `D_U`/`Test` (có cả nhãn Novel), và công thức room $e^{2s}$ (cùng việc bỏ kẹp trần 10) được chỉnh sau khi xem kết quả quét lệch phân bố (E3) và stress-test `18×`.

### 1.2. Đóng góp 1 — Cổng room thích nghi độ phân tán như một mô-đun cắm thêm (`Suite 6` & `Suite 9`)
- **Dữ kiện `Suite 6` (cùng 5C micro, cùng neo khóa, dùng chung 1 trần $R_a$ tính từ Pass 1 của `MNG⁻`):** Cắm thêm trần $R_a$ làm tăng `All` trung bình ở **cả 6/6 luật gộp**, trên **6/6 tập `D_U`** và **5/5 tập `Test_ind`**:
  - `MNG`: `D_U All` `57.68 → 59.11` (**+1.42**, 22/24, $p=8.3\times 10^{-7}$); `D_U New` (Hung) `51.88 → 51.74` (`-0.15`); `D_U New_kp` `38.18 → 43.94` (**+5.76**); `Test_ind All` `60.19 → 61.69` (**+1.50**, 20/20, $p=1.9\times 10^{-6}$); `Test_ind New` (Hung) `49.90 → 51.86` (`+1.97`); `Test_ind New_kp` `40.41 → 47.11` (**+6.70**).
  - `GANC`: `D_U All` `57.58 → 58.60` (**+1.02**, 22/24, $p=1.3\times 10^{-5}$); `D_U New` `52.16 → 51.70` (`-0.46`); `D_U New_kp` `38.19 → 42.90` (**+4.71**); `Test_ind All` `59.94 → 61.16` (**+1.22**, 18/20, $p=9.5\times 10^{-6}$); `Test_ind New` `50.05 → 50.72` (`+0.66`); `Test_ind New_kp` `39.79 → 45.50` (**+5.71**).
  - `GDL`: `D_U All` `54.45 → 56.31` (**+1.86**, 21/24, $p=4.6\times 10^{-5}$); `D_U New` `49.03 → 49.07` (`+0.04`); `D_U New_kp` `31.99 → 38.55` (**+6.56**); `Test_ind All` `57.64 → 59.59` (**+1.95**, 19/20, $p=1.3\times 10^{-4}$); `Test_ind New` `45.84 → 48.31` (`+2.47`); `Test_ind New_kp` `35.38 → 42.83` (**+7.45**).
  - `Sparse-AvgLink`: `D_U All` `53.79 → 55.65` (**+1.87**, 24/24, $p=1.2\times 10^{-7}$); `D_U New` `47.03 → 46.80` (`-0.23`); `D_U New_kp` `30.53 → 37.21` (**+6.68**); `Test_ind All` `56.77 → 58.86` (**+2.08**, 20/20, $p=1.9\times 10^{-6}$); `Test_ind New` `43.73 → 46.46` (`+2.73`); `Test_ind New_kp` `33.45 → 41.26` (**+7.80**).
  - `AvgLink-5C`: `D_U All` `53.47 → 55.50` (**+2.03**, 24/24, $p=1.2\times 10^{-7}$); `D_U New` `46.60 → 46.46` (`-0.14`); `D_U New_kp` `29.80 → 37.03` (**+7.23**); `Test_ind All` `56.43 → 58.71` (**+2.28**, 20/20, $p=1.9\times 10^{-6}$); `Test_ind New` `43.30 → 46.21` (`+2.91`); `Test_ind New_kp` `32.59 → 41.09` (**+8.50**).
  - `GCA-Agg`: `D_U All` `53.70 → 55.27` (**+1.57**, 22/24, $p=5.1\times 10^{-6}$); `D_U New` `46.12 → 46.09` (`-0.03`); `D_U New_kp` `29.65 → 35.64` (**+5.99**); `Test_ind All` `57.07 → 58.94` (**+1.88**, 20/20, $p=1.9\times 10^{-6}$); `Test_ind New` `43.74 → 45.54` (`+1.80`); `Test_ind New_kp` `32.95 → 40.19` (**+7.24**).
- **Tổng hợp theo từng tập dữ liệu (`Suite 6A`, không giả định 24/20 hàng độc lập):**
  - `D_U` (6/6 tập đều dương cho cả 6 luật): tăng lớn nhất ở `IN100` (`+1.86` đến `+5.48`) và `C100-LT` (`+2.16` đến `+3.51`); vừa phải ở `Aircraft` (`+0.49` đến `+2.16`), `Cars` (`+0.30` đến `+0.88`), `Herb` (`+0.30` đến `+0.88`); **riêng trên `CUB`, mức tăng của `AvgLink-5C (+0.07)`, `Sparse-AvgLink (+0.06)` và `GCA-Agg (+0.06)` gần bằng 0**, còn `GANC (+0.82)`, `MNG (+0.67)`, `GDL (+0.38)` vẫn tăng.
  - `Test_ind` (5/5 tập đều dương cho cả 6 luật): mẫu hình tương tự (`CUB`: `AvgLink +0.06`, `Sparse-AvgLink +0.06`, `GCA-Agg +0.07` gần 0; `GANC +0.79`, `MNG +0.75`, `GDL +0.38`).
- **Kiểm chứng tự ước lượng room (`Suite 9`, mỗi luật tự tính $\hat{r}, s, R_a$ từ Pass 1 của chính nó, đưa vào Phụ lục):**
  - Cả 5 luật kia đều tăng rõ rệt so với không room (`D_U`: `+0.98` đến `+1.63 pp`; `Test_ind`: `+1.18` đến `+1.91 pp`), và **không luật nào vượt `MNG-2p-s`** (`D_U 59.11` / `Test_ind 61.69`): `GANC-selfR 58.56 / 61.12` (`-0.55 / -0.57` vs `MNG-2p-s`), `GDL-selfR 56.04 / 59.42`, `Sparse-AvgLink-selfR 55.42 / 58.63`, `GCA-Agg-selfR 55.24 / 58.95`, `AvgLink-5C-selfR 55.11 / 58.34`.
  - Dùng chung $R_a$ từ Pass 1 của `MNG⁻` (Bảng 3) thực tế giúp 5 luật kia **cao hơn nhẹ (`+0.03` đến `+0.39 pp`)** so với tự ước lượng (trừ `GCA-Agg` trên `Test_ind`: `+0.01`), tức không hề thiên vị bất lợi cho các baseline.
- **Nguồn & bộ lọc:** `suite6_room_plugin.csv`, `suite9_self_room.csv`, lọc 24 hàng `D_U` và 20 hàng `Test_ind`.

### 1.3. So sánh với Nhóm A (baseline gốc KHÔNG dùng room của MNG — Bảng 1 & Bảng 2 chính)
- **Dữ kiện:**
  - `D_U` (24 hàng, Macro `All`): `MNG-2p-s` (`59.11`) thắng tốt nhất trong đủ **11 baseline không room** (`HEAD, k-means, SSKM, CW-2C, CW-5C, FINCH, AvgLink-5C-noR, Sparse-AvgLink-5C-noR, GDL-5C-noR, GCA-Agg-5C, GANC-5C-noR`) ở **18/24** hàng (held-out **14/20**), chênh trung bình **+1.11 pp** ($p=0.0126$, lưu ý 24 hàng không độc lập). Tính riêng trên **8 cột Bảng 1** (`HEAD, k-means, SSKM, CW-5C, AvgLink-5C-noR, GDL-5C-noR, GCA-Agg-5C, GANC-5C-noR`) cho đúng kết quả **18/24, +1.11 pp**. So riêng với `GANC-5C-noR`: **21/24, +1.53 pp** ($p=3.7\times 10^{-5}$).
  - `Test_ind` (20 hàng, Macro `All`): `MNG-2p-s` (`61.69`) thắng tốt nhất trong **11 baseline không room** ở **16/20** hàng (held-out **13/16**), chênh trung bình **+1.41 pp** ($p=0.00017$; trên 8 cột gọn là `16/20, +1.43 pp`). So riêng với `GANC-5C-noR`: **19/20, +1.75 pp** ($p=3.8\times 10^{-6}$).
- **Nguồn & bộ lọc:** `suite1_main_98runs.csv` + `suite6_room_plugin.csv` (`room_mode == 'no_room'`), 24 hàng `D_U` / 20 hàng `Test_ind`.

### 1.4. So sánh với đủ 12 baseline (kể cả các baseline đã gắn room $R_a$ của MNG — bảng đầy đủ trong Phụ lục)
- **MNG gom lại đặc trưng của chính host so với đầu phân loại `HEAD` của host (18 hàng `D_U` và 15 hàng `Test_ind`, loại `SelEx` vì không có đầu tuyến tính):**
  - Theo lớp (Macro `All`): `MNG-2p-s` thắng `HEAD` ở **18/18 hàng `D_U` (+11.36 pp, $p_{\text{Holm}}=2.3\times 10^{-5}$)** và **15/15 hàng `Test_ind` (+8.99 pp, $p_{\text{Holm}}=1.2\times 10^{-4}$)**.
  - Theo ảnh (Micro `micro_All`): `MNG-2p-s` thắng `HEAD` ở **16/18 hàng `D_U` (+6.87 pp)** và **15/15 hàng `Test_ind` (+8.97 pp)**. Hai hàng `D_U` thua theo ảnh là `Aircraft SimGCD` (`-0.52 pp`: `54.7 vs 55.2`) và `Herbarium RLCD 200 epoch` (`-6.49 pp`: `50.7 vs 57.2`).
- **Hạng trung bình (trên 13 phương pháp = `MNG-2p-s` + 12 baseline, không gồm `MNG⁻` và `MNG-2p-orig`; `HEAD` chỉ xếp hạng trên 18/15 hàng thật):**
  - `D_U` (24 hàng, Macro `All`): **`MNG-2p-s` 1.71**, `GANC-5C` 2.58, `GDL-5C` 5.25, `CW-5C` 5.67, `AvgLink-5C-s` 5.88, `Sparse-AvgLink-5C` 6.33, `GCA-Agg-5C+R` 6.71, `CW-2C` 7.38, `SSKM` 7.92, `GCA-Agg-5C` 9.04, `k-means` 9.96, `FINCH` 10.04, `HEAD` **12.39** (18 hàng).
  - `Test_ind` (20 hàng, Macro `All`): **`MNG-2p-s` 1.45**, `GANC-5C` 2.65, `GDL-5C` 4.85, `AvgLink-5C-s` 5.75, `Sparse-AvgLink-5C` 5.85, `GCA-Agg-5C+R` 5.90, `CW-5C` 6.65, `CW-2C` 7.75, `GCA-Agg-5C` 8.70, `SSKM` 9.25, `FINCH` 10.15, `k-means` 10.55, `HEAD` **11.00** (15 hàng).
  - `Test_ind` (20 hàng, Micro `micro_All`): **`MNG-2p-s` 1.40** (`61.74` vs `GANC-5C 61.19`; thắng tốt nhất trong 12 ở **15/20, +0.33 pp**).
- **So cặp Wilcoxon (có hiệu chỉnh Holm trên 12 baseline, lưu ý các hàng cùng tập có tương quan):**
  - `D_U` (24 hàng, Macro `All`): `MNG-2p-s` (`59.11`) hơn từng baseline trong 12 với $p_{\text{Holm}} \le 0.0164$: vs `GANC-5C` (`58.60`) **17/24** (held-out **14/20**, **+0.47 pp**), trung bình **+0.51 pp** ($p_{\text{Holm}}=0.0164$); vs `HEAD` (18 hàng thật) **18/18, +11.36 pp** ($p_{\text{Holm}}=2.3\times 10^{-5}$); vs 10 baseline còn lại (trên đủ 24 hàng) **21–24/24**, **+2.80 đến +8.34 pp** ($p_{\text{Holm}} \le 7.3\times 10^{-5}$). So với **max từng hàng trong 12 baseline**: **13/24** (`+0.09 pp`, $p=0.47$).
  - `Test_ind` (20 hàng, Macro `All`): `MNG-2p-s` (`61.69`) hơn từng baseline trong 12 với $p_{\text{Holm}} \le 0.00059$: vs `GANC-5C` (`61.16`) **17/20** (held-out **14/16**, **+0.59 pp**), trung bình **+0.53 pp** ($p_{\text{Holm}}=0.00059$); vs `HEAD` (15 hàng thật) **15/15, +8.99 pp** ($p_{\text{Holm}}=1.2\times 10^{-4}$); vs 10 baseline còn lại (trên đủ 20 hàng) **17–20/20**, **+2.10 đến +8.01 pp** ($p_{\text{Holm}} \le 8.0\times 10^{-5}$). So với **max từng hàng trong 12 baseline**: **14/20** (`+0.33 pp`, $p=0.030$).
- **So sánh cùng kiểu room `MNG` vs `AvgLink-5C` (`Suite 10` + `Suite 8` + `Suite 6`, đủ 4 host gồm `RLCD`):**
  - Không room: `D_U` `57.68 vs 53.47` (**+4.21, 23/24**) | `Test_ind` `60.19 vs 56.43` (**+3.76, 19/20**).
  - Room `50/50 (1.5×)`: `D_U` `60.13 vs 56.79` (**+3.34, 23/24**; trên 3 host `BaCon/SimGCD/SelEx` là **18/18, +3.50**) | `Test_ind` `62.32 vs 59.38` (**+2.94, 19/20**; trên 3 host là **15/15, +2.99**). Chỉ thua nhẹ 1 hàng duy nhất là `air RLCD` (`-0.20 / -0.54 pp`).
  - Room 2 lượt `1.5×` (không $s$): `D_U` `59.99 vs 56.44` (**+3.55, 23/24**) | `Test_ind` `62.32 vs 59.32` (**+2.99, 19/20**).
  - Room 2 lượt thích nghi $s$: `D_U` `59.11 vs 55.50` (**+3.60, 22/24**) | `Test_ind` `61.69 vs 58.71` (**+2.98, 18/20**).
- **Nguồn & bộ lọc:** `suite1_main_98runs.csv`, `suite6_room_plugin.csv`, `suite8_avglink_old_room.csv`, `suite10_mng_room50.csv`.

### 1.5. Đánh giá bảo toàn danh tính lớp Known (`Keep-Known`: `All_kp`, `Old_kp`, `New_kp`)
- **Dữ kiện (chỉ so 8 baseline bảo toàn ID Known `0..K-1`; ghi `n/a` cho `k-means, CW-2C, CW-5C, FINCH`):**
  - `D_U` (24 hàng): `MNG-2p-s` đạt **`All_kp = 57.76`**, **`New_kp = 43.94`**, hạng trung bình **1.29/9**, thắng max 8 baseline ở **17/24** (**+0.31 pp**, $p=0.046$), thắng `GANC-5C` (`57.18`) ở **19/24** (**+0.58 pp**, $p_{\text{Holm}}=0.0012$).
  - `Test_ind` (20 hàng): `MNG-2p-s` đạt **`All_kp = 60.75`**, **`New_kp = 47.11`**, hạng trung bình **1.20/9**, thắng max 8 baseline ở **16/20** (**+0.39 pp**, $p=0.0083$), thắng `GANC-5C` (`60.12`) ở **17/20** (**+0.63 pp**, $p_{\text{Holm}}=0.00048$).
- **Nguồn & bộ lọc:** `suite1_main_98runs.csv`, cột `All_kp, Old_kp, New_kp`.

### 1.6. Kiểm toán tràn room và bước gán lại tâm cosin gần nhất (`Suite 1G`, đưa vào Phụ lục)
- **Dữ kiện (24 hàng `D_U` của `MNG-2p-s`):** Gán lại tâm cosin chỉ đổi **7.04%** nhãn (`1.47%` CUB → `16.46%` Herb), làm **tăng độ chính xác** (`Pre All 57.58 → Post All 59.11`, **+1.53 pp**; `Pre All_kp 56.03 → Post All_kp 57.76`, **+1.73 pp**), giữ tỷ lệ nhiễm Known gần ổn định (**29.87% → 30.20%**), và chỉ **3.3%** số neo Known vượt ngưỡng $R_a$ sau gán lại (so với **1.1%** trước gán lại; tỷ lệ vượt trung bình ở các neo tràn là **1.34×**).
- **Nguồn & bộ lọc:** `suite1_main_98runs.csv`, `split == 'D_U' & method == 'MNG-2p-s'`.

### 1.7. Ablation thống nhất 1 giao thức duy nhất (`Suite 2`, Bảng 5)
- **Dữ kiện (54 lượt `BaCon/SimGCD/SelEx` × 6 tập × 3 seed, giao thức mặc định `MNG-2p-s`, `High-IR = {IN100, C100, Herb}`, `FG = {Cars, Air, CUB}`):**
  - Chuẩn `MNG-2p-s`: `D_U High-IR = 61.37`, `D_U FG = 56.32`, `Test_ind High-IR = 69.70`, `Test_ind FG = 55.81`.
  - Bỏ `-InternalVol` ($W_{aa}$): **`-7.12` (`D_U` High-IR) / `-5.09` (`D_U` FG)** | **`-5.69` / `-4.89`** (`Test_ind`).
  - Bỏ `-Anchors&Room`: **`-6.61` / `-4.49`** (`D_U`) | **`-7.04` / `-5.32`** (`Test_ind`).
  - Bỏ `-VolRatio`: **`-5.50` / `-4.32`** (`D_U`) | **`-2.74` / `-3.60`** (`Test_ind`).
  - Bỏ `-MultiProto`: **`-3.35` / `-2.73`** (`D_U`) | **`-2.98` / `-2.73`** (`Test_ind`).
  - Bỏ `-RoomOnly` (`MNG⁻`): **`-2.13` / `-0.60`** (`D_U`) | **`-2.80` / `-0.51`** (`Test_ind`).
  - Bỏ `-Jaccard`: **`-0.42` / `-0.35`** (`D_U`) | **`-0.07` / `-0.39`** (`Test_ind`).
- **Nguồn & bộ lọc:** `suite2_unified_ablation.csv`.

### 1.8. Quét lệch phân bố `IR = 1..200` (`Suite 3`) và kiểm tra lệch tỷ lệ `0.33×..18×` (`Suite 4`)
- **Stress-test tỷ lệ nhãn (`Suite 4`, luôn ghi tỷ lệ thật `true_r` trên trục hoành):**
  - Ở mức `17.3×–17.8×` (nhãn danh nghĩa `18×`, 5% ảnh Known có nhãn): `MNG-2p-s` cứu sụp đổ so với bản cũ `MNG-2p-orig` (bị clip 10): `IN100 BaCon` `61.4 → 77.7` (**+16.3 pp**), `IN100 SelEx` `58.5 → 75.4` (**+16.9 pp**), `C100 BaCon` `62.6 → 75.1` (**+12.5 pp**), `C100 SimGCD` `64.2 → 69.0` (**+4.8 pp**).
  - Trên **`CUB BaCon`**: do mỗi lớp phải giữ tối thiểu 1 ảnh có nhãn nên tỷ lệ thật là **`7.4×`** (mức danh nghĩa "9×", `n_val = 6`, `MNG-2p-s = 64.7%`) và **`10.2×`** (mức danh nghĩa "18×", `n_val = 0 < 5`, cơ chế fallback quay về `MNG⁻` đạt **65.1%** so với `50/50 58.8%`).
- **Quét lệch hình dạng `IR ≥ 10` (`Suite 3`, 16 ô, `D_L` cân bằng / `D_U` lệch):**
  - Bản cũ `MNG-2p-orig`: **0/16 (-7.33 pp)**; `MNG-2p-s`: **9/16 (-0.05 pp)** so với tốt nhất trong tất cả 7 baseline.
  - So riêng với `GANC-5C` (cùng đồ thị & room): `MNG-2p-s` thắng **16/16 ô**, chênh trung bình **+4.00 pp**.
  - So riêng với `AvgLink-5C-s`: thắng **10/16 ô**, **+1.13 pp**. *(Xem mục Phải nói thẳng về `IN100 frozen IR ≥ 50`.)*
- **Nguồn & bộ lọc:** `suite3_e3_fair_ir_sweep.csv` (`target_ir >= 10`), `suite4_stress_033_to_18x.csv`.

### 1.9. Herbarium 19 (200 epoch), DINO ViT-B/16 (`Suite 7`), DINOv2 đóng băng và Thời gian chạy (`Suite 5`)
- **Herbarium 19 (200ep, `D_U`):**
  - `BaCon 200ep`: `MNG-2p-s` đạt **54.68 ± 0.39** Macro / **59.18 ± 0.35** Micro (`All_kp 54.66`), vượt `GANC-5C` (**+4.47 pp Micro**: `59.18 vs 54.71`), `CW-5C` (`55.34 Micro`), `HEAD` (`47.09 Micro`).
  - `SimGCD 200ep`: `MNG-2p-s` đạt **51.14 ± 0.37** Macro / **55.32 ± 0.22** Micro (cao hơn `HEAD 44.84` về Macro, thấp hơn `HEAD 57.92` và `AvgLink-5C-s 58.34` về Micro).
  - `RLCD 200ep`: xem mục Phải nói thẳng (`47.67` Macro / `50.66` Micro).
- **Bảng 4 — DINO ViT-B/16 (`Suite 7` + `Suite 1`, dùng mặc định `MNG-2p-s`, KHÔNG cờ `balanced=True`):**
  - `Test_trans` (đủ 15 phương pháp): `MNG-2p-s` đứng đầu (vượt `> 1 SD` hoặc rõ trên cấu hình 1 seed) ở **4/6 hàng**: `C100 BaCon 100ep` (`67.59±0.25` vs `GANC 66.96±0.62`, `CW-2C 64.13±0.05`), `C100 BaCon 200ep` (`69.40` vs `GANC 68.31`, `CW-2C 67.17`, 1 seed), `C100 RLCD` (`55.69±0.82` vs `SSKM 54.54±1.16`, `GANC 54.25±0.77`), `IN100 RLCD dlr` (`67.24±1.12` vs `GANC 66.58±0.84`, chênh `< 1 SD` nên chỉ ghi cao nhất, không khẳng định vượt trội). Hai hàng `IN100 BaCon`: xem mục Phải nói thẳng.
  - `Test_ind`: `MNG-2p-s` vượt rõ ở `IN100 BaCon 100ep` (`77.18±1.09` vs `SpAvg 75.84±0.71`) và có giá trị cao nhất (1 seed) ở `C100 BaCon 200ep` (`63.46` vs `SpAvg 62.87`); **hòa** trong khoảng sai số giữa các seed ở `IN100 RLCD dlr` (`65.87±0.20` vs `GANC 65.86±0.25`) và `C100 BaCon 100ep` (`59.86±0.34` vs `SpAvg 59.76±0.75`); thấp hơn nhẹ ở `C100 RLCD` (`53.26±1.35` vs `GDL 53.92±1.10`) và `IN100 BaCon 200ep` (`75.73` vs `SpAvg 75.87`, 1 seed).
- **DINOv2 đóng băng (6 tập, 1 lượt mỗi tập, `D_U` Macro `All`):** `MNG-2p-s` trung bình **52.08%** (so với `GANC-5C 50.43`, `GDL-5C 50.25`, `AvgLink-5C-s 48.44`, `SSKM 46.68`, `CW-5C 45.80`, `k-means 40.38`). Khi **không room** (`Suite 6`), `MNG⁻` đạt **50.80%** vượt `GANC-5C-noR 48.52%` (**+2.28 pp**).
- **Thời gian chạy và bộ nhớ (`Suite 5`, RTX 4050 + CPU):** Khoảng tổng thời gian của `MNG-2p-s` là **0.95 giây** (`CUB`, `28 MB RAM / 36 MB VRAM`) đến **12.19 giây** (`Herbarium 19`, `367 MB RAM / 1.18 GB VRAM`); `IN100-LT` `1.12 s`, `C100-LT` `1.19 s`. Trên Herbarium, `MNG-2p-s` chậm hơn `SSKM (0.68 s)`, `k-means (1.58 s)`, `CW-5C (8.68 s)`, `AvgLink-5C-s (7.94 s)`, ngang `GANC-5C (10.88 s)`, nhanh hơn `GDL-5C (13.36 s)`.
- **Nguồn & bộ lọc:** `suite1_main_98runs.csv`, `suite5_runtime_memory.csv`, `suite6_room_plugin.csv`, `suite7_table4_dino_trans.csv`.

---

## PHẦN 2. KHÔNG ĐƯỢC VIẾT (CÁC CÂU / SỐ SAI ĐÃ BỊ BÁC BỎ)

- **KHÔNG** viết rằng giữ liên kết nội bộ $W_{aa}$ là ý tưởng mới của bài. Thể tích trong normalized cut vốn đã gồm liên kết nội bộ, và GANC (2011) cũng dùng. Chỉ được viết: trong khung này, bỏ $W_{aa}$ làm giảm `7.12 / 5.09 pp` (`D_U` High-IR / FG) và `5.69 / 4.89 pp` (`Test_ind`, `Suite 2`).
- **KHÔNG** viết `"các luật không có W_aa thua vì thiếu W_aa"`. `GDL`, `AvgLink`, `GCA-Agg` còn khác ở trọng số cạnh và cấu trúc đồ thị; bằng chứng nhân quả duy nhất cho $W_{aa}$ là ablation trong `Suite 2`.
- **KHÔNG** viết luật gộp MNG hơn GANC trên `D_U` thường khi không có room (`57.68` vs `57.58`, $p=0.46$).
- **KHÔNG** viết `"mỗi hàng trung bình 3 seed train"` (`BaCon` trên `Cars, Air, CUB` có 5 seed train).
- **KHÔNG** viết `"không dùng nhãn Novel hay Test để chọn bất cứ siêu tham số nào"` (4 hằng số gốc chọn trên 7 lượt phát triển có dùng độ chính xác `D_U`/`Test`, và công thức room $e^{2s}$ sửa sau khi thấy kết quả E3 và 18×).
- **KHÔNG** viết `GCA-Agg+R` thắng theo ảnh `"vì gộp mạnh các lớp đầu, đổi lại thua nặng về Macro và New"` (sai trên `IN100 BaCon`, nơi `GCA-Agg+R` đạt `All 75.84`, `Few 64.54 > 63.36`, `uFew 52.71 > 51.10`, `micro_All 84.38 > 79.05`; nguyên nhân chưa được kiểm chứng nên bỏ chữ "vì").
- **KHÔNG** gọi mức trên CUB là `"18×"` hay `"9×"` mà không ghi tỷ lệ thật (`10.2×` và `7.4×`).
- **KHÔNG** gọi là `"đứng đầu"` khi chênh nhỏ hơn độ lệch chuẩn giữa các seed (như `IN100 RLCD Test_ind 65.87 vs 65.86`, `C100 BaCon 100ep Test_ind 59.86 vs 59.76`).
- **KHÔNG** viết `MNG-2p-s` đạt `58.63` trên 24 hàng `D_U` hay `New_kp 37.90 → 43.41` (đó là số lẫn 26 hàng; đúng 24 hàng là `59.11` và `38.18 → 43.94`).
- **KHÔNG** viết `"thắng 6/6 hàng DINO Test_trans"` (`GANC 80.43 > 80.33` ở `IN100 BaCon 100ep` và `CW-2C 81.95 > 81.51` ở `IN100 BaCon 200ep`), và **KHÔNG** ghi công cho room trên 6 hàng này (`MNG-2p-s − MNG⁻` chỉ `-0.12` đến `+0.42 pp`).
- **KHÔNG** viết `E3 IR ≥ 10` là `+0.06 pp` (tính đủ 7 baseline là `9/16, -0.05 pp`).
- **KHÔNG** viết thời gian chạy `1.1–12.2 s` (phải là `0.95–12.19 s` hay `0.9–12.2 s` vì CUB là `0.95 s`).
- **KHÔNG** viết `19/24` là thắng "tốt nhất mọi baseline" khi bảng có 12 baseline; **KHÔNG** gọi `D_U` là "transductive splits" gộp chung `Test_trans`; **KHÔNG** gọi 4 host là "four GCD backbones".
- **KHÔNG** giữ lại bất kỳ lỗi cũ nào của bản thảo trước: bỏ `"12× faster"`, bỏ `W_aa "+9.4 pp"`, bỏ `"never recovering to ep 0"`, bỏ cú sốc epoch-1 `"explaining"` DINOv2 đóng băng khỏi tóm tắt/phần chính, bỏ `"synergy (34/34 wins)"`, bỏ `"assumption-free / completely / load-bearing / isolates five causal facts / verified by E1–E6B"`, bỏ mã nội bộ `E1–E6B`, bỏ câu `"Class-adaptive room remains open"`, sửa câu ngược nghĩa `82.7% vs 84.9%`, sửa `65.9 vs 64.3` (`64.3` là `AvgLink-5C`, `HEAD` là `59.2`), và không mô tả GCA gốc là phương pháp gộp phân cấp không train.

---

## PHẦN 3. PHẢI NÓI THẲNG TRONG BÀI (GIỚI HẠN & KẾT QUẢ BẤT LỢI)

1. **Khoảng cách hẹp với `GANC-5C` trong cùng khung:** Với cùng khung 5C + đồ thị $W$ + khóa neo + room $R_a$, `GANC-5C` chỉ kém `MNG-2p-s` trung bình **0.51 pp** trên `D_U` (17/24, $p=0.016$) và **0.53 pp** trên `Test_ind` (17/20, $p=0.00059$), và nhỉnh nhẹ trên **CUB (-0.12 pp `D_U`, -0.08 pp `Test_ind`)** và **Herbarium (-0.42 pp `D_U`)**. Khi **không có room**, `MNG⁻` và `GANC-5C-noR` gần như hòa trên `D_U` (`57.68 vs 57.58`, `+0.11 pp`, $p=0.46$) và chênh nhỏ trên `Test_ind` (`60.19 vs 59.94`, `+0.25 pp`, $p=0.076$). Trong 24 hàng `D_U`, baseline mạnh nhất của Nhóm A (11 baseline không room) là **`GANC-5C-noR` ở 19/24 hàng**, và có **12/24 hàng chênh tuyệt đối dưới 1 điểm**.
2. **Độ chính xác trung bình theo ảnh (`micro_All`) trên `D_U`:** `MNG-2p-s` có trung bình 24 hàng cao nhất (**63.54%** vs `GDL-5C 62.62%`, `GANC-5C 62.46%`, `GCA-Agg-5C+R 61.82%`), nhưng chỉ đứng đầu so với cả 12 baseline ở **9/24 hàng** (trung bình so với max 12 baseline là `-1.43 pp`). Trên `IN100 BaCon`, `GCA-Agg-5C+R` đạt `84.38%` Micro (cao hơn `MNG-2p-s 79.05%` tới **+5.33 pp**) đồng thời gần ngang Macro (`75.84 vs 76.79`) và cao hơn ở `Few` (`64.54 vs 63.36`) lẫn `uFew` (`52.71 vs 51.10`); trên `IN100 SelEx`, `GCA-Agg-5C+R` cao hơn **+8.27 pp** Micro (`81.30 vs 73.03`). Nguyên nhân chưa được phân tích sâu.
3. **Herbarium 19 `RLCD 200 epoch` (theo ảnh):** `MNG-2p-s` chỉ đạt **50.66%** Micro (`47.67%` Macro), thấp hơn rõ rệt so với `HEAD` (**57.15%**), `FINCH` (**56.08%**), `GCA-Agg-5C` (**54.83%**) và `AvgLink-5C-s` (**53.50%**).
4. **Cách chấm Hungarian vs Keep-Known cho hiệu ứng của room:** Trên 24 hàng `D_U`, với cách khớp **Hungarian**, thêm room **không làm `New` tăng** (trên cả 6 luật, $\Delta\text{New}$ chỉ từ `-0.46` đến `+0.04 pp`; riêng `MNG` là `51.88 → 51.74`, `-0.15 pp`), mà tăng chủ yếu ở **`Old` (`+2.74 pp`)**. Ngược lại, với **`Keep-Known`**, room tăng mạnh **`New_kp` (`38.18 → 43.94`, `+5.76 pp`)** trên `D_U` (và `+4.71` đến `+7.23 pp` ở cả 6 luật). Trên `Test_ind`, room tăng cả `New` Hungarian (`+1.97 pp`) lẫn `New_kp` (`+6.70 pp`). Phải báo cả hai cách chấm.
5. **Cái giá của công thức có $s$ so với room `1.5×` cũ & so sánh với `AvgLink-5C-50`:**
   - Trên phân bố chuẩn (`D_L` và `D_U` cùng tỷ lệ 50/50), `MNG-2p-s` thấp hơn `MNG-2p-orig` (`1.5×`) trung bình **`-0.89 pp`** trên `D_U` (`59.11 vs 59.99`) và **`-0.63 pp`** trên `Test_ind` (`61.69 vs 62.32`).
   - Nếu đưa **`AvgLink-5C-50`** (biết trước tỷ lệ 50/50, room `1.5×`) vào Nhóm A trong khi `MNG-2p-s` không dùng tiên nghiệm 50/50, `MNG-2p-s` chỉ còn thắng **13/24 trên `D_U` (`+0.20 pp`, $p=0.83$)** và **12/20 trên `Test_ind` (`+0.55 pp`, $p=0.13$)**.
   - Đối chứng công bằng (`Suite 10`): khi cả hai cùng dùng room `50/50`, `MNG-50` thắng `AvgLink-5C-50` ở **18/18 cặp `D_U` (+3.50 pp)** và **15/15 cặp `Test_ind` (+2.99 pp)** trên `BaCon/SimGCD/SelEx`, và **23/24 cặp `D_U` (+3.34 pp)** / **19/20 cặp `Test_ind` (+2.94 pp)** khi tính đủ cả `RLCD`.
6. **Tính hậu nghiệm (post-hoc) khi chọn hằng số và sửa room:** 4 hằng số gốc được chọn trên 7 lượt phát triển (có dùng độ chính xác `D_U`/`Test`), và công thức room $e^{2s}$ được chỉnh sau khi xem kết quả lỗi của bản `1.5×` trên E3 và stress-test `18×`.
7. **Khi `D_U` lệch mạnh so với `D_L` (`Suite 3`, `IR ≥ 10` và Bảng 4 `Test_trans`):** Trần $R_a$ tự mở ra nên `MNG-2p-s` trở về gần bằng `MNG⁻` (chênh trung bình **`-0.05 pp`** trên 16 ô `Suite 3 IR ≥ 10`, và `-0.12` đến `+0.42 pp` trên 6 hàng DINO `Test_trans`). Lợi ích ở đây là không bị trần sai phá hỏng, không phải room chủ động tăng điểm. Trên `IN100 frozen IR ≥ 50`, `MNG-2p-s` thua `AvgLink-5C-s` từ **`4.30` đến `6.29 pp`**.
8. **DINOv2 đóng băng trên `IN100-LT` và `C100-LT`:** Trên `IN100-LT` đóng băng, `AvgLink-5C-s` (**84.91%**) và `GDL-5C` (**83.66%**) cao hơn `MNG-2p-s` (**82.65%**); trên `C100-LT` đóng băng, `GDL-5C` (**74.42%**) cao hơn `MNG-2p-s` (**73.28%**).
9. **Bảng 4 DINO `Test_trans` (`Suite 7`):** Trên `IN100 BaCon 200ep` (authors' settings), `CW-2C` đạt **81.95%** cao hơn `MNG-2p-s` (**81.51%**); trên `IN100 BaCon 100ep`, `GANC-5C` (**80.43%**) và `CW-2C` (**80.38%**) ngang/nhỉnh hơn `MNG-2p-s` (**80.33%**).
10. **Tương quan p-value và hiệu ứng nhỏ trên `CUB`:** 24 hàng `D_U` và 20 hàng `Test_ind` chia sẻ cùng tập dữ liệu nên p-value Wilcoxon không độc lập tuyệt đối. Ở cấp tập dữ liệu, dù 6/6 tập `D_U` và 5/5 tập `Test_ind` đều dương với cả 6 luật, riêng trên `CUB` mức tăng của `AvgLink-5C`, `Sparse-AvgLink` và `GCA-Agg` chỉ khoảng **`+0.06` đến `+0.07 pp`** (gần bằng 0).
11. **Quét IR (trung bình 4 tổ hợp, `Suite 3`):** Ở `IR = 100` và `IR = 200`, `AvgLink-5C-s` nhỉnh hơn `MNG-2p-s` (**74.29** và **72.84** so với **74.07** và **72.45**). `MNG-2p-s` cao hơn ở `IR = 1` (`81.99 vs 77.70`), `IR = 10` (`79.57 vs 75.50`) và `IR = 50` (`75.70 vs 74.63`).
12. **`CUB` thiếu nhãn (`Suite 4`):** Ở tỷ lệ thật **`7.4×`** và **`10.2×`**, `GANC-5C` cao hơn `MNG-2p-s` (**64.96 vs 64.68** ở `7.4×`; **65.96 vs 65.15** ở `10.2×`).
