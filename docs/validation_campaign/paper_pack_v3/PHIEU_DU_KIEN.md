# PHIẾU DỮ KIỆN (PHỤC VỤ TÁC GIẢ TỰ VIẾT TÓM TẮT & BẢN THẢO IJCAI-27)

> **Quy tắc sử dụng:** Mọi con số dưới đây đều trích trực tiếp từ các file CSV trong `ket_qua_khong_train\paper_pack_v3\` (`suite1` đến `suite12` + `dataset_stats.csv`, chạy trên RTX 4050, không train thêm, không sửa `mng_group.py`, khóa công thức `MNG-2p-s`). Phiếu này chỉ cung cấp **dữ kiện đã kiểm chứng**, không viết sẵn đoạn văn tiếng Anh cho bài.

## 0. Bảng quy ước tên (Thống nhất 100% giữa bài, bảng, hình và CSV)

> **Quy tắc đặt tên hiển thị cho người đọc:** Tên trơn (`GANC`, `GDL`, `AvgLink`, `Sparse-AvgLink`, `GCA-Agg`) **LUÔN là bản KHÔNG có room của MNG**. Khi gắn thêm cổng room thích nghi $R_a$ của MNG thì ghi thêm **`+R`** (`GANC+R`, `GDL+R`, `AvgLink+R`, `Sparse-AvgLink+R`, `GCA-Agg+R`). Không dùng các hậu tố nội bộ `-s`, `-noR`, `-5C-s`, `(1.5x)` trong nhãn hiển thị cho người đọc.

| Tên trong bài / hình | Tên trong file CSV (`paper_pack_v3`) | Nghĩa chính xác |
|---|---|---|
| `HEAD` | `HEAD` | Đầu phân loại tuyến tính của host (`n/a` trên `SelEx` vì không có đầu tuyến tính) |
| `$k$-means` (`$k$-m`) | `k-means` | $k$-means cosin $C$ cụm trên $X_U$ (không dùng $D_L$, không giữ ID Known) |
| `SSKM` | `SSKM` | Semi-supervised $k$-means (neo $D_L$, không room) |
| `CW-2C` / `CW-5C` | `CW-2C` / `CW-5C` | Cap-Ward trên $2C$ / $5C$ micro + khóa neo Known (không room, không giữ ID Known) |
| `FINCH` | `FINCH` | Phân cấp 1-NN không tham số về $C$ cụm (không dùng $D_L$, không giữ ID Known) |
| `AvgLink` / `AvgLink+R` | `AvgLink-5C-noR` / `AvgLink-5C-s` | Average-linkage cosin trên $5C$ micro + khóa neo, không room / gắn room $R_a$ |
| `AvgLink (50/50)` | `AvgLink-5C-50` | Average-linkage $5C$ gắn room cố định $50/50$ ($1.5\,n_{L,a}+5$, chỉ dùng trong đối chứng Phụ lục) |
| `AvgLink (2p-1.5)` | `AvgLink-5C-2p15` | Average-linkage $5C$ gắn room 2 lượt $1.5\times$ không $s$ (chỉ dùng trong Phụ lục) |
| `Sparse-AvgLink` / `Sparse-AvgLink+R` | `Sparse-AvgLink-5C-noR` / `Sparse-AvgLink-5C` | Average-linkage trên đúng đồ thị thưa $W$ của MNG, không room / gắn room $R_a$ |
| `GDL` / `GDL+R` | `GDL-5C-noR` / `GDL-5C` | Graph Degree Linkage trên $5C$ micro + khóa neo, không room / gắn room $R_a$ |
| `GCA-Agg` / `GCA-Agg+R` | `GCA-Agg-5C` / `GCA-Agg-5C+R` | Phép gộp ma trận kề kiểu GCA trên $5C$ micro + khóa neo, không room / gắn room $R_a$ |
| `GANC` / `GANC+R` | `GANC-5C-noR` / `GANC-5C` | Luật $\Delta\mathrm{NAssoc}$ (Tabatabaei et al., 2012) trên đúng đồ thị $W$ của MNG, không room / gắn room $R_a$ |
| `MNG⁻` | `MNG-` | MNG Pass 1 (không có room, $R_a = +\infty$) |
| `MNG-2p` | `MNG-2p-orig` | MNG 2 lượt cũ dùng hệ số cố định $1.5$, kẹp $\hat{r}\le 10$ (không có $e^{2s}$) |
| `MNG (50/50)` | `MNG-50` / `MNG (50/50)` | MNG dùng room cố định 50/50 ($1.5\,n_{L,a}+5$, chỉ dùng trong stress-test / Phụ lục) |
| **`MNG-2p-s`** | `MNG-2p-s` | **MNG 2 lượt mặc định khóa**: phòng neo thích nghi độ phân tán $e^{2s}$, không kẹp trần 10, fallback về `MNG⁻` khi $|A_{\text{val}}|<5$ |

---

## 0.1. Thống kê tập dữ liệu thật & số epoch huấn luyện (đo trực tiếp từ file đặc trưng)

| Tập dữ liệu | $K$ | $C$ | $N_L$ | $N_U$ | $N_{\text{test}}$ | Lớp lớn nhất | Lớp nhỏ nhất | IR thật (gộp $D_L+D_U$) | Lớp Known $<3$ nhãn |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **IN100-LT** | 50 | 100 | 3.166 | 9.039 | 5.000 | 1.280 | 6 | **213.3** *(tên cấu hình gọi là LT)* | 0 |
| **C100-LT** | 80 | 100 | 3.788 | 5.966 | 10.000 | 450 | 4 | **112.5** *(thường gọi IR 100)* | 3 |
| **Herbarium 19** | 341 | 683 | 8.869 | 25.356 | — | 646 | 14 | **46.1** *(dài đuôi tự nhiên)* | 0 |
| **Stanford Cars** | 98 | 196 | 767 | 2.303 | 8.041 | 40 | 4 | **10.0** | 10 |
| **FGVC-Aircraft** | 50 | 100 | 645 | 1.948 | 3.333 | 66 | 7 | **9.4** | 0 |
| **CUB-200** | 100 | 200 | 571 | 1.698 | 5.794 | 29 | 3 | **9.7** | 23 |

- **Số epoch của các host trong Bảng 1 (không đồng đều, PHẢI ghi rõ ở Mục 4.1 và chú thích Bảng 1):**
  - `IN100-LT`, `C100-LT`: `BaCon`, `SimGCD`, `RLCD` train **100 epoch**; `SelEx` train **20 epoch**.
  - `Cars`, `Aircraft`, `CUB`: `BaCon`, `SimGCD`, `RLCD` train **100 epoch**; `SelEx` train **50 epoch**.
  - `Herbarium 19`: trong Bảng 1, `BaCon`, `SimGCD`, `SelEx` train **50 epoch**, còn `RLCD` train **200 epoch** (bản **200 epoch** của `BaCon` và `SimGCD` nằm ở Bảng 5).
- **Số seed huấn luyện (tổng 78 lượt train cho 24 hàng `D_U` và 66 lượt cho 20 hàng `Test_ind`):** `BaCon` trên `Cars`, `Aircraft`, `CUB` có **5 seed train (`0..4`)**; **21 hàng còn lại mỗi hàng có 3 seed train (`0..2`)**. Mỗi lượt train chấm trung bình qua 3 seed gom cụm (`0, 1, 2`).
- **Tập phát triển (`DEV_SET`, 4 hàng):** `(Air, BaCon)`, `(Cars, BaCon)`, `(CUB, BaCon)`, `(C100, BaCon)`. Held-out: **20/24 hàng `D_U`** và **16/20 hàng `Test_ind`**.
- **Lưu ý về `rlcd_cars_s0_100ep_dinov2`:** Cùng 100% cấu hình với seed 1 và 2 (`ep=100, dw=1.0, cross_w=0.5, fc_temp=0.1, difflr=False`), không NaN/crash, nhưng loss SGD vọt mạnh ở epoch 3, 7 và 14 (`loss=11.72, 13.02, 13.3`) dẫn tới hội tụ kém (`ep 100 loss=4.51` so với `2.10` và `1.98` ở s1/s2; `HEAD D_U = 31.4` so với `57.9 / 58.7`). **Vẫn giữ nguyên seed 0** trong mọi bảng và báo cáo trung thực. Nếu bỏ seed 0 này: hàng `Cars RLCD` vẫn thắng trên `D_U` (**59.69** so với `CW-5C 59.17`), nhưng trên `Test_ind` thành thua sát nút (`57.75` so với `CW-2C 57.81`), làm tỷ lệ thắng Best-11 trên `Test_ind` đổi từ **16/20** thành **15/20**.
- **Lưu ý về mọi p-value:** Các hàng chia sẻ cùng một tập dữ liệu có tương quan với nhau (không độc lập hoàn toàn); luôn đọc kèm bảng theo cấp tập dữ liệu (`6/6` tập `D_U`, `5/5` tập `Test_ind`).
- **Lưu ý về `HEAD` trên `SelEx` (`n/a`):** `SelEx` không có đầu phân loại tuyến tính (file `.npz` lưu `logits_du` toàn số `0.0` → `argmax = 0` → `1/C`). Mọi bảng ghi `n/a`; trung bình và kiểm định `HEAD` chỉ tính trên **18 hàng `D_U`** và **15 hàng `Test_ind`** (`BaCon, SimGCD, RLCD`).

---

## PHẦN 1. NHỮNG ĐIỀU ĐƯỢC PHÉP VIẾT (KÈM SỐ, NGUỒN CSV, BỘ LỌC, ĐIỀU KIỆN)

### 1.1. Công thức khóa `MNG-2p-s` (Method)
- **Dữ kiện:** Pass 1 chạy `MNG⁻` ($R_a = +\infty$) trên đồ thị $k$-NN hai chiều trọng số Jaccard có cả thể tích nội bộ $W_{aa}$ và $5C$ micro-prototype + $K$ neo Known khóa cứng. Tập neo hợp lệ $A_{\text{val}} = \{a < K : n_{L,a} \ge 3\}$. Nếu $|A_{\text{val}}| < 5$, trả về luôn kết quả Pass 1 (`MNG⁻`). Ngược lại:
  $$r_a = \frac{\max(n^{(1)}_{U,a}, 0.5)}{n_{L,a}}, \quad \hat{r} = \max(0.1, \mathrm{med}_{a \in A_{\text{val}}}(r_a)), \quad s = 1.4826 \cdot \mathrm{MAD}(\log r_a), \quad R_a = \hat{r}\, n_{L,a}\, \max(1.5, e^{2s}) + 5.$$
  Pass 2 chỉ chạy lại vòng gộp heap trên cùng đồ thị $W$ đã lưu với trần $R_a$. Không kẹp trần trên `10` cho $\hat{r}$.
- **Điều kiện (thống nhất với Mục 4.1 và Mục 3.6):** Thuật toán **không đọc nhãn của `D_U` hay `Test` khi chạy suy luận**. Tuy nhiên 4 hằng số gốc được chọn trên 7 lượt phát triển bằng độ chính xác `D_U`/`Test` (có cả Novel), và công thức room $e^{2s}$ (bỏ kẹp 10) được chỉnh sau khi xem kết quả quét IR và stress-test tỷ lệ nhãn.

### 1.2. Đóng góp 1 — Cổng room thích nghi độ phân tán cắm vào 6 luật gộp (`Suite 6` & `Suite 9`, Bảng 2 & S5)
- **Dữ kiện `Suite 6` (cùng $5C$ micro, cùng neo khóa, dùng chung 1 trần $R_a$ tính từ Pass 1 của `MNG⁻`):** Cắm thêm `+R` tăng `All` ở **cả 6/6 luật gộp**, trên **6/6 tập `D_U`** và **5/5 tập `Test_ind`**:
  - `MNG` (`MNG⁻ → MNG-2p-s`): `D_U All` `57.68 → 59.11` (**+1.42**, 22/24, $p=8.3\times 10^{-7}$); `D_U New` (Hung) `51.88 → 51.74` (`-0.15`); `D_U New_kp` `38.18 → 43.94` (**+5.76**); `Test All` `60.19 → 61.69` (**+1.50**, 20/20, $p=1.9\times 10^{-6}$); `Test New` `49.90 → 51.86` (`+1.97`); `Test New_kp` `40.41 → 47.11` (**+6.70**).
  - `GANC → GANC+R`: `D_U All` `57.58 → 58.60` (**+1.02**, 22/24); `D_U New` `52.16 → 51.70` (`-0.46`); `D_U New_kp` `38.19 → 42.90` (**+4.71**); `Test All` `59.94 → 61.16` (**+1.22**, 18/20); `Test New` `50.05 → 50.72` (`+0.66`); `Test New_kp` `39.79 → 45.50` (**+5.71**).
  - `GDL → GDL+R`: `D_U All` `54.45 → 56.31` (**+1.86**, 21/24); `D_U New` `49.03 → 49.07` (`+0.04`); `D_U New_kp` `31.99 → 38.55` (**+6.56**); `Test All` `57.64 → 59.59` (**+1.95**, 19/20); `Test New` `45.84 → 48.31` (`+2.47`); `Test New_kp` `35.38 → 42.83` (**+7.45**).
  - `Sparse-AvgLink → Sparse-AvgLink+R`: `D_U All` `53.79 → 55.65` (**+1.87**, 24/24); `D_U New` `47.03 → 46.80` (`-0.23`); `D_U New_kp` `30.53 → 37.21` (**+6.68**); `Test All` `56.77 → 58.86` (**+2.08**, 20/20); `Test New` `43.73 → 46.46` (`+2.73`); `Test New_kp` `33.45 → 41.26` (**+7.80**).
  - `AvgLink → AvgLink+R`: `D_U All` `53.47 → 55.50` (**+2.03**, 24/24); `D_U New` `46.60 → 46.46` (`-0.14`); `D_U New_kp` `29.80 → 37.03` (**+7.23**); `Test All` `56.43 → 58.71` (**+2.28**, 20/20); `Test New` `43.30 → 46.21` (`+2.91`); `Test New_kp` `32.59 → 41.09` (**+8.50**).
  - `GCA-Agg → GCA-Agg+R`: `D_U All` `53.70 → 55.27` (**+1.57**, 22/24); `D_U New` `46.12 → 46.09` (`-0.03`); `D_U New_kp` `29.65 → 35.64` (**+5.99**); `Test All` `57.07 → 58.94` (**+1.88**, 20/20); `Test New` `43.74 → 45.54` (`+1.80`); `Test New_kp` `32.95 → 40.19` (**+7.24**).
- **Theo từng tập dữ liệu (`Suite 6A`):** Tăng trên **6/6 tập `D_U`** và **5/5 tập `Test_ind`** cho cả 6 luật; riêng trên `CUB`, mức tăng của `AvgLink (+0.07)`, `Sparse-AvgLink (+0.06)` và `GCA-Agg (+0.06)` gần bằng 0.
- **Kiểm chứng tự ước lượng (`Suite 9`, Bảng S5):** Khi mỗi luật tự tính $R_a$ từ Pass 1 của chính nó, cả 5 luật đều tăng rõ so với không room (`+0.98` đến `+1.63 pp` `D_U`; `+1.18` đến `+1.91 pp` Test), **không luật nào vượt `MNG-2p-s`**, và dùng chung $R_a$ từ `MNG⁻` thực tế còn giúp 5 luật kia nhỉnh hơn nhẹ (`+0.03` đến `+0.39 pp`).

### 1.3. So sánh với Nhóm A (11 baseline gốc KHÔNG có room — Bảng 1)
- `D_U` (24 hàng, Macro `All`): `MNG-2p-s` (`59.11`) thắng tốt nhất trong đủ **11 baseline không room** (`HEAD, k-means, SSKM, CW-2C, CW-5C, FINCH, AvgLink, Sparse-AvgLink, GDL, GCA-Agg, GANC`) ở **18/24** hàng (held-out **14/20**), chênh **+1.11 pp** ($p=0.0126$). Tính trên 8 cột hiển thị Bảng 1 ra đúng **18/24, +1.11 pp**. So riêng `GANC` (không room): **21/24, +1.53 pp**; ở mức từng lượt train (78 lượt): **64/78** (`+1.48 ± 1.92 pp`).
- `Test_ind` (20 hàng, Macro `All`): `MNG-2p-s` (`61.69`) thắng tốt nhất trong **11 baseline không room** ở **16/20** hàng (held-out **13/16**), chênh **+1.41 pp** ($p=0.00017$). So riêng `GANC` (không room): **19/20, +1.75 pp**; ở mức từng lượt train (66 lượt): **62/66** (`+1.65 ± 1.85 pp`).

### 1.4. So sánh với HEAD và đủ 12 baseline (kể cả các bản `+R` — Bảng S1/S2)
- **So với đầu phân loại `HEAD` của chính host (18 hàng `D_U`, 15 hàng `Test_ind`, loại `SelEx`):**
  - Theo lớp (Macro): `MNG-2p-s` thắng `HEAD` **18/18 hàng `D_U` (+11.36 pp, $p_{\text{Holm}}=2.3\times 10^{-5}$)** và **15/15 hàng `Test_ind` (+8.99 pp, $p_{\text{Holm}}=1.2\times 10^{-4}$)**.
  - Theo ảnh (Micro): `MNG-2p-s` thắng `HEAD` **16/18 hàng `D_U` (+6.87 pp)** và **15/15 hàng `Test_ind` (+8.97 pp)**. Hai hàng `D_U` thua theo ảnh: `Aircraft SimGCD` (`-0.52 pp`) và `Herbarium RLCD 200e` (`-6.49 pp`).
- **Hạng trung bình trên 13 phương pháp (`MNG-2p-s` + 12 baseline; `HEAD` trên 18/15 hàng):**
  - `D_U` Macro: **`MNG-2p-s` 1.71**, `GANC+R` 2.58, `GDL+R` 5.25, `CW-5C` 5.67, `AvgLink+R` 5.88, `Sparse-AvgLink+R` 6.33, `GCA-Agg+R` 6.71, `CW-2C` 7.38, `SSKM` 7.92, `GCA-Agg` 9.04, `k-means` 9.96, `FINCH` 10.04, `HEAD` 12.39.
  - `Test_ind` Macro: **`MNG-2p-s` 1.45**, `GANC+R` 2.65, `GDL+R` 4.85, `AvgLink+R` 5.75, `Sparse-AvgLink+R` 5.85, `GCA-Agg+R` 5.90, `CW-5C` 6.65, `CW-2C` 7.75, `GCA-Agg` 8.70, `SSKM` 9.25, `FINCH` 10.15, `k-means` 10.55, `HEAD` 11.00.
  - `Test_ind` Micro: **`MNG-2p-s` 1.40** (`61.74` vs `GANC+R 61.19`; thắng max 12 ở **15/20, +0.33 pp**).
- **So cặp từng baseline (Wilcoxon-Holm, lưu ý tương quan giữa các hàng cùng tập):**
  - `D_U`: vs `GANC+R` (`58.60`) **17/24** (held-out **14/20 +0.47**), **+0.51 pp** ($p_{\text{Holm}}=0.0164$; mức lượt train: **55/78**, `+0.49 ± 1.06`); vs `HEAD` (18 hàng) **18/18, +11.36 pp** ($p_{\text{Holm}}=2.3\times 10^{-5}$); vs 10 baseline còn lại (24 hàng) **21–24/24, +2.80 đến +8.34 pp** ($p_{\text{Holm}} \le 7.3\times 10^{-5}$). So max cả 12 baseline: **13/24 (+0.09, $p=0.47$)**.
  - `Test_ind`: vs `GANC+R` (`61.16`) **17/20** (held-out **14/16 +0.59**), **+0.53 pp** ($p_{\text{Holm}}=0.00059$; mức lượt train: **47/66**, `+0.49 ± 0.81`); vs `HEAD` (15 hàng) **15/15, +8.99 pp** ($p_{\text{Holm}}=1.2\times 10^{-4}$); vs 10 baseline còn lại (20 hàng) **17–20/20, +2.10 đến +8.01 pp** ($p_{\text{Holm}} \le 8.0\times 10^{-5}$). So max cả 12 baseline: **14/20 (+0.33, $p=0.030$)**.
- **So mức từng lượt train `MNG-2p-s` vs `MNG⁻`:** `D_U` **68/78** (`+1.36 ± 1.65 pp`); `Test_ind` **62/66** (`+1.41 ± 1.59 pp`).
- **So cùng 4 kiểu room `MNG` vs `AvgLink` (`Suite 10` + `Suite 8`, Bảng S6):** không room **+4.21 / +3.76** (23/24, 19/20); 50/50 **+3.34 / +2.94** (23/24, 19/20; 3 host không RLCD là 18/18 +3.50 / 15/15 +2.99); 2p-1.5 **+3.55 / +2.99** (23/24, 19/20); 2p-s **+3.60 / +2.98** (22/24, 18/20).

### 1.5. Keep-Known (`All_kp, Old_kp, New_kp`, Bảng S3) & Kiểm toán tràn room (Bảng S9)
- **Keep-Known (8 baseline bảo toàn ID Known; `n/a` cho `k-means, CW-2C, CW-5C, FINCH`):** `MNG-2p-s` đạt **`All_kp = 57.76` (`New_kp = 43.94`)**, hạng **1.29/9** trên `D_U` (thắng max 8 ở **17/24 +0.31**, vs `GANC+R 57.18` **19/24 +0.58**), và **`60.75` (`47.11`)**, hạng **1.20/9** trên `Test_ind` (thắng max 8 ở **16/20 +0.39**, vs `GANC+R 60.12` **17/20 +0.63**).
- **Kiểm toán tràn room (`Suite 1G`, 24 hàng `D_U`):** Gán lại tâm cosin chỉ đổi **7.04%** nhãn (`1.47%` CUB → `16.46%` Herb), tăng `All` **+1.53 pp** (`57.58 → 59.11`) và `All_kp` **+1.73 pp**, giữ nhiễm Known ổn định (`29.87% → 30.20%`), chỉ **3.3%** neo vượt $R_a$ sau gán lại (trước gán lại `1.1%`; tỷ lệ vượt trung bình `1.34×`).

### 1.6. Ablation thống nhất (`Suite 2`, Bảng 4)
- Chuẩn `MNG-2p-s`: `D_U High-IR = 61.37`, `D_U FG = 56.32`, `Test_ind High-IR = 69.70`, `Test_ind FG = 55.81`.
- Bỏ `W_{aa}`: **`−7.12 / −5.09`** (`D_U`) | **`−5.69 / −4.89`** (`Test_ind`). Bỏ `Anchors & room`: **`−6.61 / −4.49`** | **`−7.04 / −5.32`**. Bỏ chuẩn hóa thể tích: **`−5.50 / −4.32`** | **`−2.74 / −3.60`**. Bỏ `5C` ($C$ thay $5C$): **`−3.35 / −2.73`** | **`−2.98 / −2.73`**. Bỏ room (`MNG⁻`): **`−2.13 / −0.60`** | **`−2.80 / −0.51`**. Bỏ Jaccard: **`−0.42 / −0.35`** | **`−0.07 / −0.39`**.

### 1.7. Quét IR (`Suite 3`, Hình 2a) & Quét tỷ lệ nhãn (`Suite 4`, Hình 2b & Hình S1)
- **Quét IR (`IR ≥ 10`, 16 ô, `D_L` cân bằng / `D_U` lệch):** `MNG-2p` (cũ) thắng **0/16 (−7.33 pp)**; `MNG-2p-s` đạt **9/16 (−0.05 pp)** so với max 7 baseline, thắng **`GANC+R` 16/16 ô (+4.00 pp)**, và thắng `AvgLink+R` **10/16 (+1.13 pp)**. Trung bình 4 tổ hợp theo từng mốc IR: `MNG-2p-s` hơn `AvgLink+R` ở IR 1 (`81.99 vs 77.70`), IR 10 (`79.57 vs 75.50`), IR 50 (`75.70 vs 74.63`), nhưng thua nhẹ ở IR 100 (`74.07 vs 74.29`) và IR 200 (`72.45 vs 72.84`).
- **Quét tỷ lệ nhãn (trục hoành ghi tỷ lệ thật `true_r`, trung bình 4 cấu hình có mốc cuối `17.55` ≈ `17.5`):** tại mức `17.3–17.8×`, `MNG-2p-s` cứu sụp đổ so với bản `MNG-2p` (clip 10): `IN100 BaCon` `61.4 → 77.7 (+16.3)`, `IN100 SelEx` `58.5 → 75.4 (+16.9)`, `C100 BaCon` `62.6 → 75.1 (+12.5)`, `C100 SimGCD` `64.2 → 69.0 (+4.8)`. Trên `CUB` (`7.4×` và `10.2×`, `n_val=0` kích hoạt fallback về `MNG⁻` đạt `65.1%` vs `50/50 58.8%`): xem Mục 3.12 (`GANC+R` cao hơn).

### 1.8. Bảng 3 (DINO ViT-B/16), Bảng 5 (Herbarium 200ep), DINOv2 đóng băng (Bảng S8), Thời gian (Bảng S10)
- **DINO `Test_trans` (Bảng 3, không cờ balanced):** `MNG-2p-s` đứng đầu **4/6 hàng** (`C100 BaCon 100e 67.6`, `200e 69.4`, `C100 RLCD 55.7`, `IN100 RLCD dlr 67.2`); 2 hàng còn lại: `IN100 BaCon 100e` `GANC+R (80.4)` & `CW-2C (80.4)` > `MNG-2p-s (80.3)`; `IN100 BaCon 200e` **`CW-2C (81.9467 → 81.9)`** > `MNG-2p-s (81.5)`. Trên `Test_ind` (Bảng S7): vượt rõ ở `IN100 BaCon 100e` (`77.2 vs 75.8`), hòa trong SD ở `IN100 RLCD` (`65.87 vs GANC+R 65.86`) & `C100 BaCon 100e` (`59.86 vs SpAvg+R 59.76`), thua nhẹ ở `C100 RLCD` (`53.3 vs GDL+R 53.9`) & `IN100 BaCon 200e` (`75.7 vs SpAvg+R 75.9`).
- **Herbarium 19 200ep Micro All (Bảng 5):** `BaCon + MNG-2p-s` đạt **59.2%** (hơn `GANC+R 54.7%` +4.5 pp, hơn `HEAD 47.1%` +12.1 pp, ngang `CiPR 59.2%`, vượt `SimGCD 58.7%`, dưới `RLCD công bố 60.2%`). Xem Mục 3.3 về `SimGCD` và `RLCD`.
- **DINOv2 đóng băng (Bảng S8, 6 tập, 1 lượt/tập):** `MNG-2p-s` trung bình cao nhất **52.08%** (`MNG⁻ 50.80%` hơn `GANC 48.52%` **+2.28 pp**).
- **Thời gian & bộ nhớ (Bảng S10):** `MNG-2p-s` mất **0.95 s** (`CUB`, `28 MB RAM / 36 MB VRAM`) đến **12.19 s** (`Herbarium 19`, `367 MB RAM / 1.18 GB VRAM`).

---

## PHẦN 2. KHÔNG ĐƯỢC VIẾT

- **KHÔNG** dùng cùng một tên cho cả bản có room lẫn bản không room (`GANC` = không room, `GANC+R` = có room).
- **KHÔNG** viết `IN100-LT` có `IR = 100` (IR thật đo từ $D_L+D_U$ là **213.3**, max 1280 / min 6; C100 là **112.5**, max 450 / min 4).
- **KHÔNG** viết `CW-2C` trên `IN100 BaCon 200e` là `82.0` — số thật `81.9467` làm tròn 1 chữ số là **`81.9`**.
- **KHÔNG** viết room giúp tăng điểm khi `D_U` lệch mạnh (Hình 2a): từ `IR ≥ 10` trở lên `MNG-2p-s` và `MNG⁻` gần trùng nhau (`79.57/79.66`, `75.70/75.58`, `74.07/74.10`, `72.45/72.66`); phần hơn `GANC+R` đến từ **luật gộp**, còn room chỉ mở ra để không bị hỏng.
- **KHÔNG** nhận giữ liên kết nội bộ $W_{aa}$ là ý tưởng mới (Normalized Cut / GANC vốn dùng); **KHÔNG** viết "các luật khác thua vì thiếu $W_{aa}$" (chỉ ablation Suite 2 mới có bằng chứng nhân quả).
- **KHÔNG** viết luật gộp MNG hơn `GANC` trên `D_U` thường khi không có room (`57.68 vs 57.58`, $p=0.46$).
- **KHÔNG** viết `"mỗi hàng trung bình 3 seed"` (`BaCon` trên Cars/Air/CUB là 5 seed) hoặc `"không dùng nhãn Novel/Test chọn siêu tham số"` (4 hằng số gốc chọn trên 7 lượt phát triển và room chỉnh hậu nghiệm).
- **KHÔNG** viết `GCA-Agg+R` thắng Micro "vì gộp lớp đầu, thua nặng Macro/New" (sai trên `IN100 BaCon`).
- **KHÔNG** viết $e^{2s}$ giúp khi *"imbalance cao"* nói chung: lượt quét IR dùng $D_L$ cân bằng còn $D_U$ lệch (lệch phân bố giữa $D_L$ và $D_U$). Trên `C100-LT` và `IN100-LT` thật, $D_L$ và $D_U$ lệch cùng kiểu nên hệ số `0` và `1` không sập.
- **KHÔNG** viết *"mặc định ở đỉnh"* trên Bảng S15 (`BaCon`) làm bằng chứng phương pháp ổn định: hai trong ba tập của Bảng S15 (`C100`, `CUB`) nằm trong tập phát triển (`DEV_SET`), nơi các hằng số từng được chọn, nên mặc định nằm ở đỉnh là điều đương nhiên. Phải đọc trên hàng held-out duy nhất `IN100 BaCon` (`D_U` đổi tối đa `1.9 pp` theo `k`, `1.4 pp` theo `MICRO`, `< 0.6 pp` theo các hằng số còn lại, và `k = 2` hơn mặc định `+0.3 pp`) kèm Bảng S18 (`SimGCD` và `RLCD`: host không dùng khi chọn hằng số; `C100` và `CUB` dùng chung ảnh với hàng phát triển).
- **KHÔNG** đưa các câu đã bị bác (`19/24` best-of-all, `W_aa +9.4`, `12× faster`, cú sốc epoch-1 giải thích DINOv2 đóng băng, `never recovering`, `assumption-free / completely / load-bearing`, mã `E1–E6B`, gọi 4 host là 4 backbone, gọi `D_U` là transductive splits, `Class-adaptive room remains open`).

---

## PHẦN 3. PHẢI NÓI THẲNG TRONG BÀI

1. **Khoảng cách hẹp với `GANC` / `GANC+R`:** Trong cùng khung có room, `GANC+R` chỉ kém `MNG-2p-s` trung bình **0.51 pp** (`D_U`, 17/24; 55/78 lượt) và **0.53 pp** (`Test_ind`, 17/20; 47/66 lượt), nhỉnh hơn nhẹ trên CUB (`−0.12 / −0.08`) và Herbarium (`−0.42`). Khi bỏ room, `MNG⁻` và `GANC` hòa nhau trên `D_U` (`57.68 vs 57.58`, $p=0.46$). Trong 24 hàng `D_U`, baseline mạnh nhất Nhóm A là `GANC` ở 19/24 hàng và 12/24 hàng chênh tuyệt đối `< 1 pp`.
2. **Micro All trên `D_U`:** `MNG-2p-s` trung bình cao nhất (`63.54`) nhưng chỉ đứng đầu `9/24` hàng; `GCA-Agg+R` cao hơn `+5.33 pp` trên `IN100 BaCon` (`84.38 vs 79.05`, đồng thời gần ngang Macro `75.84 vs 76.79` và cao hơn `Few 64.54 vs 63.36`, `uFew 52.71 vs 51.10`) và `+8.27 pp` trên `IN100 SelEx`. Nguyên nhân chưa được kiểm chứng.
3. **Herbarium 19 200ep (Bảng 5):** `MNG-2p-s` **chỉ hơn `HEAD` trên `BaCon`** (`59.2 vs 47.1`). Trên **`SimGCD` thua `HEAD` 2.6 điểm** (`55.3 vs 57.9`), và trên **`RLCD` thua `HEAD` 6.5 điểm** (`50.7 vs 57.2`, và thua `FINCH 56.1`).
4. **DINO ViT-B/16 so với số đã công bố (Bảng 3):** Trên `IN100`, cả hai số đã công bố `BaCon-S (83.7)` và `LTL (88.4)` đều **cao hơn** số tốt nhất của ta ở Bảng 3 (`81.5`). Trên `C100`, số tốt nhất của ta (`69.4`) hơn `BaCon-S (67.2)` nhưng **thua `LTL (74.4)`**. Ngoài ra trên `IN100 BaCon 200e`, `CW-2C (81.9)` > `MNG-2p-s (81.5)`, và trên `100e`, `GANC+R (80.4)` & `CW-2C (80.4)` > `MNG-2p-s (80.3)`.
5. **Hungarian `New` vs `New_kp`:** Trên `D_U`, thêm `+R` không làm tăng `New` theo Hungarian (`−0.46` đến `+0.04 pp`; `MNG`: `51.88 → 51.74`), mà tăng `Old (+2.74)` và tăng mạnh `New_kp (+5.76)`. Phải báo cả hai.
6. **Cái giá của $e^{2s}$ và đối chứng `AvgLink (50/50)`:** Trên phân bố chuẩn, `MNG-2p-s` thấp hơn `MNG-2p` (`1.5×`) `−0.89 pp` (`D_U`) và `−0.63 pp` (`Test_ind`). Nếu đưa `AvgLink (50/50)` vào Nhóm A, `MNG-2p-s` chỉ thắng `13/24 (+0.20, p=0.83)` và `12/20 (+0.55, p=0.13)`; nhưng khi so cùng room `50/50` (`Suite 10`), `MNG (50/50)` thắng `AvgLink (50/50)` `23/24 (+3.34)` và `19/20 (+2.94)`.
7. **Tính hậu nghiệm khi chọn hằng số & sửa công thức room:** 4 hằng số gốc chọn trên 7 lượt phát triển (có dùng độ chính xác `D_U`/`Test`), công thức room $e^{2s}$ chỉnh sau khi thấy lỗi lệch phân bố.
8. **Quét IR (`IR ≥ 10`, Hình 2a):** Từ IR 10 trở lên, `MNG-2p-s` và `MNG⁻` gần trùng nhau (`79.57/79.66`, `75.70/75.58`, `74.07/74.10`, `72.45/72.66`); phần hơn `GANC+R` đến từ **luật gộp**, còn room chỉ mở ra để không phá hỏng. Trung bình 4 tổ hợp ở `IR = 100` và `200`, `AvgLink+R` nhỉnh hơn `MNG-2p-s` (`74.29 / 72.84` vs `74.07 / 72.45`), và riêng trên `IN100` đóng băng `IR ≥ 50`, `MNG-2p-s` thua `AvgLink+R` `4.3–6.3 pp`.
9. **DINOv2 đóng băng (Bảng S8):** Trên `IN100` đóng băng, `AvgLink+R (84.91)` và `GDL+R (83.66)` cao hơn `MNG-2p-s (82.65)`; trên `C100` đóng băng, `GDL+R (74.42)` cao hơn `MNG-2p-s (73.28)`.
10. **Tương quan p-value & `CUB`:** 24/20 hàng không độc lập tuyệt đối; trên `CUB`, mức tăng của `+R` cho `AvgLink`, `Sparse-AvgLink` và `GCA-Agg` gần bằng 0 (`~0.06 pp`).
11. **`CUB` thiếu nhãn (`Suite 4`):** Ở tỷ lệ thật `7.4×` và `10.2×`, `GANC+R` cao hơn `MNG-2p-s` (`65.0 vs 64.7` và `66.0 vs 65.1`).
12. **Lượt `rlcd_cars_s0_100ep_dinov2` và số epoch không đồng đều:** `rlcd_cars` seed 0 có mất ổn định loss sớm (epoch 3, 7 và nhảy lại `13.3` ở epoch 14) nên `HEAD = 31.4` so với `57.9/58.7` ở s1/s2 (vẫn giữ nguyên; nếu bỏ thì `Cars RLCD` vẫn thắng `D_U` `59.69 vs 59.17`, nhưng thua sát `Test_ind` `57.75 vs CW-2C 57.81`, tức `16/20 → 15/20`); số epoch của host khác nhau (20/50/100/200) do chi phí/cấu hình từng host.
13. **Độ nhạy hằng số (`Suite 11A` Bảng S15, `Suite 12A` Bảng S17, `Suite 12B` Bảng S18):**
    - Trên `BaCon` (`suite11a_sensitivity.csv`, Bảng S15): `C100` và `CUB` thuộc `DEV_SET` (không lấy việc mặc định ở đỉnh làm bằng chứng ổn định!). Trên hàng held-out duy nhất `IN100 BaCon`, `D_U` đổi tối đa `1.9 pp` theo `k` (`k=2` đạt `77.09`, hơn mặc định `2.5` là `76.79` `+0.30 pp`), `1.4 pp` theo `MICRO`, và `< 0.6 pp` theo các hằng số còn lại. Trên tập chuẩn 50/50, `s_coef = 0` (`70.78 / 71.37`) & `1` (`70.69 / 71.30`) cao hơn `2*` (`70.37 / 70.88`), và `offset = 0` (`70.60 / 71.27`) cao hơn `5*` (do CUB `66.64 vs 65.90`).
    - Đối chứng lý do chọn `e^{2s}` và `+5` đúng nơi chúng được đặt ra (`suite12a_stress_s_offset.csv`, Bảng S17; lưu ý `s_coef = 0` là `1.5×` **không kẹp trần 10**, khác `MNG-2p` cũ):
      - Quét lệch hình dạng `IR 10–200` (4 tổ hợp): `s_coef = 0` sập mạnh còn **68.16%** (`−7.29 pp` so với `s_coef = 2*` **75.45%**); **`s_coef = 1` vẫn sập rõ còn 71.96% (`−3.49 pp`, thua ở cả 4/4 tổ hợp)**; `s_coef = 2*` giữ **75.45%** (sát `MNG⁻ 75.50%`), đồng thời vẫn giữ nguyên lợi ích tại `IR = 1` (`81.99` vs `MNG⁻ 80.75`). `s_coef = 3` gần như không thêm gì ở `IR ≥ 10` (`75.48`) mà giảm ở stress tỷ lệ (`71.68` vs `72.03`) và tập thường.
      - Quét tỷ lệ nhãn `0.33–17.6×` (4 cấu hình) & `CUB` (`7.4×`, `10.2×`): `s_coef = 0` (không kẹp 10) đạt `74.20` ở `17.6×` (chứng minh sập ở `17.6×` của `MNG-2p` cũ là do kẹp trần `10`, còn `e^{2s}` là để chống sập khi lệch hình dạng `IR ≥ 10`). Với `offset`, `0 / 5* / 10` gần như trùng nhau trên `IR ≥ 10` (`75.45 / 75.45 / 75.44`) và `5*` chỉ nhỉnh rất nhẹ trên tỷ lệ nhãn (`72.03` vs `71.95`, `+0.08 pp`; CUB `7.4×`: `64.68 vs 64.65`) trong khi thua nhẹ `offset = 0` trên tập thường.
    - **Lý do thiết kế của hệ số `2` và cái giá của `e^{2s}`:** $e^{2s}$ đặt trần ở mức **2 độ lệch chuẩn** (ước lượng bằng MAD) trên trung vị của $\log r_a$: nếu $\log r_a$ gần chuẩn thì khoảng **~2%** neo chạm trần, còn hệ số `1` là **~16%**. Công thức được chỉnh **sau khi thấy lượt quét IR** (lưu ý đây là **lệch giữa $D_L$ cân bằng và $D_U$ lệch**, không phải mất cân bằng nói chung; trên `C100-LT`/`IN100-LT` thật hai tập lệch cùng kiểu nên `s_coef = 0, 1` không sập).
    - **Kiểm chứng độc lập hệ số `2` (`suite13_indep_s_coef.csv`, tiêu chí ghi trước ở `SUITE13_TIEU_CHI_TRUOC_KHI_CHAY.md`):** Trên 3 host/checkpoint chưa dùng khi chỉnh công thức (`SimGCD IN100`, `SimGCD C100`, `RLCD IN100 DINO ViT-B/16`; `D_L` cân bằng / `D_U` lệch, `IR 1–200`, 3 seed), **ĐẠT cả hai tiêu chí (a) và (b) trên 3/3 tổ hợp**:
      - (a) `s_coef = 2 > s_coef = 1` ở trung bình `IR ≥ 10`: `in100_simgcd` **74.03 > 70.83 (+3.20)**, `c100_simgcd` **64.94 > 63.03 (+1.91)**, `in100_rlcd_dino1` **70.20 > 68.31 (+1.89)**.
      - (b) `s_coef = 2 ≥ MNG⁻ − 0.50`: `74.03 vs 74.03 (+0.00)`, `64.94 vs 65.05 (−0.11)`, `70.20 vs 70.14 (+0.06)`.
      - Tỷ lệ neo Known có số ảnh thật trong `D_U` vượt trần $R_a$ (khớp sát lý thuyết chuẩn): `s_coef = 0`: `29.7–31.7%`; `s_coef = 1`: `14.3–19.5%`; `s_coef = 2`: `0.17–1.15%`; `s_coef = 3`: `0.00%` (riêng `c100_simgcd` tại `IR = 1`, `s_coef = 3` tụt nhẹ `71.98` so với `72.49`).
    - **Cái giá trên tập thường (`D_U / Test`, trung bình 3 tập, so với `s_coef = 0`):** `BaCon` thấp hơn **`−0.42 / −0.49 pp`**, `SimGCD` thấp hơn **`−1.51 / −1.94 pp`**, `RLCD` thấp hơn **`−0.30 / −0.19 pp`**. Riêng **`SimGCD C100`**: `MNG-2p-s` (`56.86`) thấp hơn `s_coef = 0` (`59.99`) **−3.13 pp** và ngang `MNG⁻` (`56.95`), tức ở đó room không giúp gì. Đổi lại, khi $D_L$ và $D_U$ lệch khác nhau (`Suite 12A`, 4 tổ hợp `IR ≥ 10`), `s_coef = 0` mất **−7.29 pp** và `s_coef = 1` mất **−3.49 pp**.
    - Độ nhạy trên 2 host **không dùng khi chọn hằng số** (`SimGCD` & `RLCD`, `suite12b_sensitivity_simgcd_rlcd.csv`, Bảng S18; lưu ý **`C100` và `CUB` dùng chung ảnh với hàng phát triển**, trung bình IN100/C100/CUB 3 seed):
      - `SimGCD` (mặc định `60.86 D_U / 62.94 Test`): `MICRO=10` (`61.01 / 63.43`) và `k=2.0` (`61.15 / 63.30`) nhỉnh hơn mặc định; `m_div` và `floor` gần như phẳng (`\le 0.20 pp`); `s_coef=0` (`62.37 / 64.88`, `+1.51 / +1.94`) & `1` (`62.10 / 64.57`) cao hơn rõ (chủ yếu ở C100 `59.99 vs 56.86`); `offset=0` (`61.30 / 63.51`, `+0.44 / +0.57`) hơn `5*` (riêng CUB `+1.22 / +1.56`).
      - `RLCD` (mặc định `68.63 D_U / 69.89 Test`): `MICRO=5*` sát đỉnh (`3`: `68.64 / 69.74`); `k=2.5*` sát đỉnh (`3.0`: `68.71 / 69.88`, trong khi `k=1.5` tụt `-2.31 / -2.13`); `m_div=2..3` (`68.78..68.84 / 70.14..70.23`) nhỉnh hơn `4*`; `floor` ổn định; `s_coef=0/1` (`68.93 / 70.08`) hơn nhẹ `2*`; `offset=0` (`69.10 / 70.18`, `+0.47 / +0.29`) hơn `5*` (riêng CUB `+1.54 / +1.11`).
      - **Số cộng `+5` (nói thẳng):** giữ cố định từ thiết kế ban đầu và gần như không có tác dụng khi lệch (`75.45 vs 75.45` trên `IR ≥ 10`, `+0.08 pp` trên tỷ lệ nhãn). Phần thua `offset = 0` trên tập thường hầu hết đến từ **`CUB` (`0.7–1.6 pp`)**, nơi mỗi lớp chỉ có ~6 nhãn nên `+5` là lớn; trên `IN100` và `C100` chênh dưới `0.5 pp`. **Giữ nguyên mặc định `+5`** (không khuyến nghị bỏ riêng trên từng tập như CUB vì đó là chọn hằng số theo điểm của từng tập).
14. **Sai số số lớp $\hat{C}/C \in \{0.8, 0.9, 1.0, 1.1, 1.2\}$ (`suite11b_chat_sweep.csv`, Bảng S16, Hình S4):**
    - Trung bình 3 tập (`BaCon` IN100/C100/CUB): `MNG-2p-s` đứng #1 tại `0.9C` (**66.95** `D_U` / **68.56** `Test`), `1.0C` (**70.37 / 70.88**) và `1.1C` (**70.33 / 70.74**). (Thống nhất làm tròn theo bảng: `66.95`, gốc `66.955`.)
    - **Phân rã theo từng tập tại `0.8C` (trung bình che mất khác biệt lớn):**
      - Trên **`C100`** ($K=80$), `0.8C` bị **chặn ở $\hat{C} = 81$**, nên 20 lớp Novel chỉ còn đúng **1 cụm** (`MNG-2p-s 57.23 / 61.68` vs `GANC 60.71 / 62.91`). Phải nêu rõ trong Bảng S16.
      - Trên **`IN100`** ($\hat{C} = 80$), `MNG-2p-s` vẫn **cao nhất** ở cả `D_U` (**69.01**) lẫn `Test` (**70.27**).
      - Trên **`Test`**, trung bình 3 tập của `MNG-2p-s` (`64.23`) **ngang `MNG⁻` (`64.18`)** (dưới `GANC 64.44`); câu *"cả hai bản có room tụt dưới bản không room"* chỉ đúng với trung bình `D_U` (`62.06` vs `MNG⁻ 62.67` & `GANC 63.24`).
      - Lời giải thích *"trần room cản việc gộp vào neo khi thiếu ngân sách cụm"* chỉ là **phỏng đoán**, chưa kiểm chứng nhân quả (ghi rõ là phỏng đoán).
    - **Tại `1.2C`:** trung bình `GANC+R` nhỉnh hơn (`70.26 / 70.41` vs `70.17 / 70.03`), chủ yếu do trên **`CUB` (`1.2C`)** `MNG-2p-s` đạt **`63.90`** (`D_U`) / `62.42` (`Test`), thấp hơn `GANC` (**`65.94`** / `64.30`) và `GANC+R` (`65.90` / `64.29`). Trên `IN100` (`1.2C`) và `C100` (`1.2C`), `MNG-2p-s` vẫn dẫn đầu (`78.46 / 79.12` và `68.17` `D_U`).
