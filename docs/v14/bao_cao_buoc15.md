# Báo cáo Bước 15: Lượt chạy cuối cho bảng bài báo (27/12/2026)

- **Hoàn thành 100% cả 3 mức ưu tiên** trước mốc chốt 18:00 ngày 27/12 (toàn bộ 188 lượt chạy trong `score_mng.py` đều đã tải về và chấm xong; không sửa `mng_group.py`, không thêm loss).
- **Nguồn số liệu:** [report_mng.md](file:///D:/gcd-hosts/Ke_hoach_y_tuong_1_2/v14/report_mng/report_mng.md), [all_scores.csv](file:///D:/gcd-hosts/Ke_hoach_y_tuong_1_2/v14/report_mng/all_scores.csv), [kmeans_tac_gia.csv](file:///D:/gcd-hosts/Ke_hoach_y_tuong_1_2/v14/kmeans_tac_gia.csv), [step15_map.json](file:///D:/gcd-hosts/Ke_hoach_y_tuong_1_2/v14/runs_r14/step15_map.json).
- **Tổng hợp kiểm định MNG trên toàn bộ 7 tập (host thường, `report_mng.md`):**
  - **G1 (lệch cao): PASS** | **G2 (fine-grained): PASS**
  - **G3a ("giúp lớp đuôi `Few`"): PASS 7/7 tập**
  - **G3b ("giúp lớp Novel hiếm `uFew`"): PASS trên ImageNet-100-LT và Herbarium 19** (không tự nhận trên CIFAR-100-LT, Aircraft, CUB)
  - **G4 ("tốt hơn trên Test không dùng giả định kích thước `MNG-`" & "tốt hơn theo kiểu quy nạp `MNG-ind`"): PASS 6/6 tập có Test**

---

## 1. Bảng Herbarium 19 — 200 epoch, 3 seed (`mean ± std`, `D_U`)

*Mốc công bố (DINOv2 ViT-B/14, trung bình theo ảnh): SimGCD **58,7**, CiPR **59,2**, RLCD **60,2**. Lưu ý: `score_mng.py` lưu chỉ số theo ảnh là `micro All` (`All` theo ảnh), còn tách `All / Old / New / Few / uFew` là trung bình theo lớp.*

| Host (200 ep, 3 seed) | Cách gom | **Theo ảnh (`micro All`)** | Theo lớp `All` | `Old` (theo lớp) | `New` (theo lớp) | `Few` (theo lớp) | `uFew` (theo lớp) |
|---|---|---:|---:|---:|---:|---:|---:|
| **BaCon** | `HEAD` | 47,1 ± 0,9 | 31,5 ± 0,4 | 44,2 ± 1,2 | 18,9 ± 0,8 | 13,7 ± 0,2 | 4,0 ± 1,0 |
| **BaCon** | `RAW+KM` | 38,6 ± 0,6 | 39,2 ± 0,6 | 35,1 ± 0,9 | 43,3 ± 0,8 | 31,6 ± 0,4 | 38,9 ± 0,4 |
| **BaCon** | `SSKM` | 48,6 ± 0,4 | 48,6 ± 0,6 | 57,9 ± 1,1 | 39,3 ± 0,2 | 36,5 ± 1,0 | 29,8 ± 1,1 |
| **BaCon** | `RAW+CW` | 52,9 ± 0,4 | 45,2 ± 0,2 | 43,2 ± 0,4 | 47,2 ± 0,7 | 36,5 ± 0,3 | 42,0 ± 1,0 |
| **BaCon** | **`MNG-`** | **58,4 ± 0,9** | 53,6 ± 0,6 | 59,6 ± 0,7 | 47,6 ± 0,5 | 44,9 ± 0,4 | 41,3 ± 0,6 |
| **BaCon** | **`MNG`** | **61,3 ± 0,3** | **56,3 ± 0,1** | **64,6 ± 0,3** | **48,1 ± 0,4** | **47,3 ± 1,1** | 41,4 ± 2,2 |
| **SimGCD** | `HEAD` | 57,9 ± 0,7 | 44,8 ± 0,4 | 54,3 ± 0,8 | 35,4 ± 0,1 | 27,6 ± 0,6 | 20,3 ± 1,3 |
| **SimGCD** | `RAW+KM` | 47,7 ± 0,5 | 47,2 ± 0,2 | 54,0 ± 0,7 | 40,5 ± 0,9 | 37,0 ± 0,9 | 32,5 ± 1,3 |
| **SimGCD** | `SSKM` | 50,8 ± 0,3 | 46,5 ± 0,4 | 55,8 ± 1,2 | 37,3 ± 0,5 | 32,6 ± 0,8 | 25,6 ± 1,2 |
| **SimGCD** | `RAW+CW` | 55,3 ± 0,3 | 50,9 ± 0,1 | 58,6 ± 0,3 | 43,1 ± 0,2 | 41,5 ± 0,4 | 35,1 ± 1,1 |
| **SimGCD** | **`MNG-`** | **55,3 ± 0,4** | 50,7 ± 0,2 | 58,6 ± 0,2 | 42,9 ± 0,2 | 39,2 ± 0,5 | 31,9 ± 0,9 |
| **SimGCD** | **`MNG`** | **59,6 ± 0,7** | **52,8 ± 0,1** | **62,9 ± 0,4** | 42,6 ± 0,2 | **41,6 ± 0,8** | 30,5 ± 0,2 |

**Đối chiếu thêm các bản Herbarium 50 epoch (`micro All` theo ảnh / `All` theo lớp):**
- `BaCon 50ep` (3 seed): `MNG 55,2 ± 0,9` / `51,2` (`MNG- 53,5`, `RAW+KM 37,4`, `RAW+CW 49,4`)
- `SimGCD 50ep` (3 seed): `MNG 56,3 ± 0,5` / `51,7` (`MNG- 52,4`, `RAW+KM 43,4`, `RAW+CW 52,4`)
- `SelEx 50ep` (3 seed): `MNG 53,2 ± 0,9` / `48,5` (`MNG- 51,0`, `RAW+KM 37,4`, `RAW+CW 47,7`, `HEAD = "-"`)
- `BaCon slow 50ep` (1 seed): `MNG 59,1` / `54,5` (`MNG- 57,0`)
- `SimGCD slow 50ep` (1 seed): `MNG 58,7` / `53,2` (`MNG- 54,2`)

**Kết luận Luật H:**
- **BaCon 200ep + MNG đạt `61,3 ± 0,3` theo ảnh** (vượt RLCD 60,2 là **+1,1 điểm**, cả 3 seed đều > 61,0, độ lệch chuẩn chỉ 0,3). Theo Luật H: **được viết "vượt RLCD 60,2"**, kèm bắt buộc nêu rõ ngay bên cạnh giả định MNG dùng (số ảnh Known chưa nhãn xấp xỉ số ảnh có nhãn).
- **`MNG-` đạt `58,4 ± 0,9`** (< 60,2): **KHÔNG** viết "vượt cả khi không cần giả định".
- **SimGCD 200ep + MNG đạt `59,6 ± 0,7`** (HEAD tự chạy `57,9 ± 0,7` sát công bố 58,7; MNG vượt SimGCD 58,7 và CiPR 59,2).

---

## 2. Bảng L: Luật chọn learning rate (`slow` trừ thường, đo bằng MNG)

*Thước đo theo Luật L: MNG, trung bình `Test All` và `D_U All` (Herbarium chỉ có `D_U`), trung bình hai host. Ngưỡng 60 chọn sau khi biết IN100, C100, Aircraft, nên **CUB, Cars, Herbarium là 3 phép thử thật**.*

| Tập dữ liệu | 1-NN `D_L` | Dự báo Luật L | Host | `s0` (`D_U / Test`) | `s1` (`D_U / Test`) | `s2` (`D_U / Test`) | TB host | **TB 2 host** | Kết quả dự báo |
|---|---:|---|---|---:|---:|---:|---:|---:|---|
| ImageNet-100-LT | 92,1 | `slow` *(đã biết)* | BaCon | +6,6 *(+7,0 / +6,1)* | +5,3 *(+4,2 / +6,4)* | +6,8 *(+4,9 / +8,7)* | +6,22 | **+7,06** | *(tập chọn ngưỡng)* |
| ImageNet-100-LT | 92,1 | `slow` *(đã biết)* | SimGCD | +7,4 *(+9,8 / +5,0)* | +7,9 *(+10,2 / +5,6)* | +8,4 *(+9,7 / +7,1)* | +7,91 | — | — |
| **CUB** | **84,6** | **`slow` (> 0)** | BaCon | +4,9 *(+5,1 / +4,7)* | +5,4 *(+5,9 / +4,9)* | +6,1 *(+7,1 / +5,1)* | +5,48 | **+6,19** | **ĐÚNG** |
| **CUB** | **84,6** | **`slow` (> 0)** | SimGCD | +6,9 *(+7,7 / +6,1)* | +6,4 *(+7,2 / +5,6)* | +7,4 *(+7,5 / +7,3)* | +6,90 | — | — |
| CIFAR-100-LT IR 100 | 72,4 | `slow` *(đã biết)* | BaCon | +8,6 *(+9,5 / +7,8)* | +8,9 *(+9,4 / +8,3)* | +8,7 *(+8,9 / +8,5)* | +8,72 | **+9,23** | *(tập chọn ngưỡng)* |
| CIFAR-100-LT IR 100 | 72,4 | `slow` *(đã biết)* | SimGCD | +11,3 *(+13,4 / +9,2)* | +9,6 *(+11,6 / +7,7)* | +8,3 *(+8,8 / +7,8)* | +9,74 | — | — |
| **Cars** | **38,4** | **thường (< 0)** | BaCon | -1,9 *(-2,1 / -1,8)* | -1,3 *(-1,8 / -0,8)* | -2,0 *(-0,8 / -3,2)* | -1,72 | **+0,25** | **SAI** *(2 host trái dấu)* |
| **Cars** | **38,4** | **thường (< 0)** | SimGCD | +2,9 *(+2,6 / +3,2)* | +4,1 *(+4,3 / +3,9)* | -0,3 *(-0,1 / -0,4)* | +2,23 | — | — |
| **Herbarium 19** | **34,9** | **thường (< 0)** | BaCon | +3,7 | — | — | +3,70 | **+2,40** | **SAI** *(cả 2 host dương)* |
| **Herbarium 19** | **34,9** | **thường (< 0)** | SimGCD | +1,1 | — | — | +1,10 | — | — |
| Aircraft | 24,2 | thường *(đã biết)* | BaCon | -5,0 *(-5,7 / -4,2)* | -4,9 *(-5,0 / -4,8)* | -5,1 *(-5,6 / -4,5)* | -4,98 | **-2,89** | *(tập chọn ngưỡng)* |
| Aircraft | 24,2 | thường *(đã biết)* | SimGCD | +0,2 *(-0,3 / +0,7)* | +0,1 *(-1,6 / +1,9)* | -2,8 *(-5,2 / -0,4)* | -0,81 | — | — |

**Kết luận Luật L (chốt trước):** **TRƯỢT (sai 2/3 phép thử thật: `Cars` và `Herbarium`).**
- **Không viết luật ngưỡng 60 vào phần phương pháp.**
- Bảng chính giữ nguyên learning rate của tác giả cho mọi tập nhỏ (Aircraft, Cars, CUB) và Herbarium; bản backbone học chậm trên ImageNet-100-LT và CIFAR-100-LT được trình bày là một lựa chọn riêng cho DINOv2; **báo đầy đủ cả hai tốc độ học cho mọi tập** trong phụ lục/bảng đối chiếu.

---

## 3. Bảng D: BaCon với DINO ViT-B/16 (100 epoch, 3 seed, nhóm 27–29)

*So sánh cùng backbone DINO ViT-B/16 với số công bố của BaCon-S và LTL (`k-means` trên Test).*

| Tập dữ liệu | Công bố BaCon-S / LTL | Split | `HEAD` | `RAW+KM` | `SSKM` | `RAW+CW` | `MNG-` | **`MNG`** | `MNG-ind` | `MNG - RAW+KM` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **ImageNet-100-LT** | **83,7 / 88,4** | **Test** | 58,4 ± 0,2 | **78,1 ± 1,1** | 72,9 ± 1,4 | 80,4 ± 0,6 | 80,5 ± 0,3 | **82,2 ± 0,4** | 77,5 | **+4,0** |
| **ImageNet-100-LT** | — | `D_U` | 54,7 ± 0,7 | 60,9 ± 0,6 | 64,8 ± 1,5 | 70,6 ± 1,1 | 74,8 ± 0,8 | **77,2 ± 1,3** | — | **+16,3** |
| **CIFAR-100-LT IR 100** | **67,2 / 74,4** | **Test** | 55,8 ± 0,2 | **62,2 ± 0,3** | 64,0 ± 0,5 | 64,1 ± 0,0 | 67,5 ± 0,2 | **68,9 ± 0,1** | 62,8 | **+6,7** |
| **CIFAR-100-LT IR 100** | — | `D_U` | 49,1 ± 0,8 | 47,4 ± 0,6 | 55,3 ± 0,8 | 52,1 ± 0,4 | 56,2 ± 0,5 | **59,2 ± 1,2** | — | **+11,8** |

- Trên cùng đặc trưng DINO ViT-B/16, MNG cải thiện mạnh trên cả hai tập (`+4,0` / `+6,7` Test; `+16,3` / `+11,8` `D_U`). Tuy nhiên `RAW+KM` tự chạy thấp hơn số BaCon công bố ~5 điểm (xem mục **"BaCon gốc"** bên dưới), nên bài chỉ so sánh chính thức với các bản tự chạy cùng giao thức.

---

## 4. Kết quả SelEx trên đủ 7 tập dữ liệu (`HEAD = "-"`)

*SelEx không có đầu phân loại tham số (head) theo đúng thiết kế, nên cột `HEAD` ghi là `"-"`.*

| Tập dữ liệu | Split | Số seed | `HEAD` | `RAW+KM` | `SSKM` | `RAW+CW` | `MNG-` | **`MNG`** | `MNG-ind` | `MNG - best old` | `Few` (MNG) | `uFew` (MNG) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ImageNet-100-LT | `D_U` | 3 | - | 58,4 | 61,5 | 65,3 | 69,3 | **72,8** | — | **+7,5** | 53,2 | 37,9 |
| ImageNet-100-LT | Test | 3 | - | 72,8 | 70,8 | 75,3 | 77,4 | **78,3** | 74,6 | **+3,1** | 64,4 | 53,0 |
| CIFAR-100-LT IR 100 | `D_U` | 3 | - | 49,1 | 61,3 | 60,4 | 64,0 | **68,7** | — | **+7,4** | 46,5 | 41,7 |
| CIFAR-100-LT IR 100 | Test | 3 | - | 65,7 | 65,8 | 66,2 | 69,2 | **71,2** | 69,3 | **+5,0** | 57,9 | 51,8 |
| CIFAR-100-LT IR 50 | `D_U` | 1 | - | 59,4 | 68,3 | 68,6 | 71,0 | **73,6** | — | **+5,0** | 55,5 | 44,4 |
| CIFAR-100-LT IR 50 | Test | 1 | - | 72,8 | 70,4 | 76,0 | 77,4 | **79,6** | 75,8 | **+3,6** | 68,8 | 59,7 |
| **Herbarium 19 (50ep)** | **`D_U`** | **3** | - | 37,1 *(img 37,4)* | 43,7 *(44,0)* | 40,9 *(47,7)* | 46,4 *(51,0)* | **48,5 *(img 53,2)*** | — | **+4,7** | 40,9 | 36,0 |
| Aircraft | `D_U` | 3 | - | 46,2 | 44,8 | 46,3 | 47,6 | **48,7** | — | **+2,4** | 30,8 | 22,3 |
| Aircraft | Test | 3 | - | 50,2 | 48,3 | 48,0 | 51,6 | **54,1** | 50,7 | **+3,9** | 47,5 | 48,7 |
| Cars | `D_U` | 3 | - | 44,0 | 46,1 | 46,4 | 47,9 | **49,1** | — | **+2,7** | 33,8 | 26,2 |
| Cars | Test | 3 | - | 46,7 | 46,7 | 47,8 | 50,5 | **51,4** | 46,2 | **+3,6** | 41,1 | 34,3 |
| CUB | `D_U` | 3 | - | 59,7 | 59,8 | 65,5 | 63,2 | **65,8** | — | **+0,3** | 51,6 | 42,7 |
| CUB | Test | 3 | - | 67,6 | 63,7 | 69,5 | 70,9 | **73,0** | 66,3 | **+3,5** | 68,6 | 60,4 |

- MNG thắng **100% các tập và split trên SelEx** (`+0,3` đến `+7,5` so với `best old`, và `+2,5` đến `+19,5` so với `RAW+KM`).

---

## 5. Phân tích lỗi (`N->K`, `N->N'`, tỷ trọng lỗi, `starved`) trên các host bảng chính

*Định dạng mỗi ô: `N->K / N->N' (share N->K / share N->N') | st = starved`. Thấp hơn là tốt hơn.*

| Tập | Host | Split | `RAW+KM` | `RAW+CW` | **`MNG`** |
|---|---|---|---|---|---|
| IN100 | BaCon | `D_U` | 20,9 / 25,3 (40% / 48%) \| st=28,2 | 11,4 / 31,2 (24% / 66%) \| st=26,2 | **4,7** / 23,2 (15% / 72%) \| st=**20,0** |
| IN100 | BaCon | Test | 10,0 / 20,6 (22% / 46%) \| st=14,4 | 6,7 / 20,1 (17% / 50%) \| st=10,7 | **6,1** / **18,0** (17% / 51%) \| st=**10,7** |
| IN100 | BaCon slow | `D_U` | 25,2 / 17,2 (50% / 35%) \| st=23,1 | 14,5 / 19,8 (38% / 52%) \| st=18,4 | **6,3** / **13,3** (28% / 61%) \| st=**15,6** |
| IN100 | BaCon slow | Test | 9,1 / 11,0 (29% / 35%) \| st=11,6 | 4,6 / 7,9 (21% / 35%) \| st=4,0 | 5,0 / 9,7 (24% / 45%) \| st=7,3 |
| IN100 | SimGCD | `D_U` | 23,9 / 31,0 (33% / 43%) \| st=42,2 | 23,1 / 31,5 (32% / 44%) \| st=44,0 | **8,8** / 34,4 (15% / 60%) \| st=43,8 |
| IN100 | SimGCD | Test | 16,7 / 27,7 (25% / 41%) \| st=24,2 | 13,7 / 29,4 (19% / 41%) \| st=28,9 | **8,8** / **24,3** (17% / 46%) \| st=**18,0** |
| IN100 | SimGCD slow | `D_U` | 23,8 / 23,6 (38% / 37%) \| st=32,9 | 21,7 / 26,9 (34% / 42%) \| st=36,0 | **9,1** / **20,4** (23% / 51%) \| st=**28,2** |
| IN100 | SimGCD slow | Test | 13,3 / 16,9 (28% / 35%) \| st=16,7 | 9,8 / 13,0 (24% / 31%) \| st=10,9 | 10,7 / 18,1 (26% / 44%) \| st=16,2 |
| IN100 | SelEx | `D_U` | 23,8 / 26,7 (37% / 42%) \| st=31,8 | 19,8 / 26,4 (37% / 49%) \| st=25,8 | **10,1** / **24,9** (25% / 60%) \| st=**22,7** |
| IN100 | SelEx | Test | 14,8 / 23,5 (27% / 43%) \| st=19,1 | 14,0 / 19,6 (28% / 40%) \| st=14,7 | **10,0** / 19,8 (23% / 46%) \| st=**12,7** |
| C100 IR100 | BaCon | `D_U` | 47,5 / 6,0 (48% / 6%) \| st=22,8 | 41,1 / 4,4 (53% / 6%) \| st=22,2 | **19,4** / 5,5 (36% / 10%) \| st=22,8 |
| C100 IR100 | BaCon | Test | 33,7 / 9,5 (23% / 6%) \| st=23,9 | 30,5 / 9,1 (21% / 6%) \| st=21,7 | **22,9** / **8,0** (19% / 7%) \| st=**10,0** |
| C100 IR100 | BaCon slow | `D_U` | 41,0 / 7,3 (43% / 8%) \| st=21,1 | 32,1 / 4,2 (52% / 7%) \| st=18,9 | **15,0** / **3,7** (42% / 10%) \| st=**17,8** |
| C100 IR100 | BaCon slow | Test | 17,4 / 2,9 (16% / 3%) \| st=6,1 | 15,3 / 2,8 (17% / 3%) \| st=3,9 | **10,7** / 6,3 (14% / 8%) \| st=5,0 |
| C100 IR100 | SimGCD | `D_U` | 41,2 / 6,8 (34% / 6%) \| st=23,3 | 35,0 / 6,3 (33% / 6%) \| st=26,1 | **22,6** / 8,3 (28% / 10%) \| st=27,2 |
| C100 IR100 | SimGCD | Test | 32,1 / 8,3 (20% / 5%) \| st=20,6 | 34,7 / 9,3 (20% / 6%) \| st=29,4 | **23,1** / **7,8** (17% / 6%) \| st=**9,4** |
| C100 IR100 | SimGCD slow | `D_U` | 35,1 / 5,5 (31% / 5%) \| st=21,1 | 29,7 / 2,2 (31% / 2%) \| st=22,8 | **11,7** / 6,1 (21% / 11%) \| st=25,6 |
| C100 IR100 | SimGCD slow | Test | 23,1 / 6,2 (18% / 5%) \| st=15,6 | 21,4 / 8,1 (19% / 7%) \| st=16,1 | **16,8** / 6,7 (18% / 7%) \| st=**8,9** |
| C100 IR100 | SelEx | `D_U` | 39,8 / 8,7 (34% / 8%) \| st=21,7 | 36,6 / 3,9 (45% / 5%) \| st=20,0 | **18,5** / 7,5 (34% / 14%) \| st=22,8 |
| C100 IR100 | SelEx | Test | 35,6 / 8,5 (21% / 5%) \| st=18,3 | 32,5 / 8,6 (19% / 5%) \| st=20,0 | **27,8** / **7,4** (19% / 5%) \| st=**11,7** |
| Herb 200ep | BaCon | `D_U` | 35,0 / 27,6 (37% / 29%) \| st=31,7 | 25,9 / 22,2 (36% / 31%) \| st=23,8 | **20,2** / 23,6 (34% / 40%) \| st=26,9 |
| Herb 200ep | SimGCD | `D_U` | 27,0 / 29,8 (34% / 37%) \| st=36,3 | 23,2 / 25,2 (34% / 37%) \| st=31,0 | **19,3** / 25,9 (31% / 42%) \| st=33,0 |
| Herb 50ep | SelEx | `D_U` | 36,2 / 30,8 (38% / 32%) \| st=33,7 | 28,7 / 27,7 (36% / 34%) \| st=27,9 | **25,7** / **27,6** (36% / 38%) \| st=30,0 |
| Aircraft | BaCon | `D_U` / Test | 21,2/30,1 st=34,0 \| 24,0/33,1 st=26,4 | 16,2/31,9 st=36,3 \| 20,7/38,1 st=33,2 | 17,8/31,3 st=34,7 \| **20,6**/34,0 st=**21,3** |
| Aircraft | SimGCD | `D_U` / Test | 17,8/31,0 st=32,2 \| 19,0/32,9 st=23,8 | 14,9/31,2 st=30,2 \| 17,4/36,4 st=27,1 | **14,1**/32,0 st=32,7 \| **17,4**/33,0 st=24,4 |
| Aircraft | SelEx | `D_U` / Test | 24,7/25,2 st=26,9 \| 26,9/27,1 st=27,1 | 20,3/25,1 st=28,7 \| 25,9/29,2 st=28,9 | 20,7/27,2 st=32,4 \| **20,7**/28,6 st=**21,1** |
| Cars | BaCon | `D_U` / Test | 23,8/26,2 st=32,0 \| 20,9/32,1 st=24,1 | 17,2/28,7 st=33,6 \| 15,6/36,3 st=26,5 | 18,2/**25,7** st=**29,5** \| **15,1**/**31,5** st=**20,8** |
| Cars | SimGCD | `D_U` / Test | 18,7/27,2 st=31,9 \| 19,4/31,7 st=24,5 | 13,3/28,9 st=31,1 \| 15,4/33,7 st=23,2 | 14,5/27,8 st=**30,2** \| **14,0**/**31,4** st=**21,4** |
| Cars | SelEx | `D_U` / Test | 27,4/29,5 st=32,2 \| 27,1/34,6 st=25,2 | 25,4/29,2 st=33,6 \| 27,3/34,3 st=28,8 | **24,3**/30,3 st=34,2 \| **23,5**/35,4 st=26,9 |
| CUB | BaCon | `D_U` / Test | 22,6/18,6 st=25,3 \| 19,1/20,3 st=19,8 | 18,7/17,6 st=26,3 \| 15,2/19,9 st=19,0 | 21,4/**16,3** st=**23,1** \| 15,8/**16,5** st=**13,9** |
| CUB | SimGCD | `D_U` / Test | 18,9/18,3 st=23,7 \| 20,1/19,4 st=17,3 | 14,5/17,5 st=24,6 \| 17,4/19,5 st=17,3 | 17,2/18,6 st=27,4 \| **13,5**/**18,9** st=**12,2** |
| CUB | SelEx | `D_U` / Test | 20,1/16,5 st=23,6 \| 20,5/16,4 st=18,2 | 17,4/13,5 st=20,2 \| 18,1/17,1 st=18,0 | 18,0/14,8 st=22,8 \| **15,2**/**15,9** st=**13,8** |

---

## 6. Tiền Modal đã dùng & bản đồ chạy (Modal + Kaggle)

### Tài khoản Modal (tháng 12 — trần \$30/tài khoản, không dùng `wstwoplh13`)

| Tài khoản Modal | Các lượt Bước 15 & `BaCon gốc` | Tổng chi tháng 12 | Còn lại (trần \$30) | Chi riêng `prototail-v14` |
|---|---|---:|---:|---:|
| `wsoneplh27` | `v14_herb_s1_200ep_bacon` (740m, 1 att) | \$25,42 | \$4,58 | \$23,42 *(gồm Herb s0 SimGCD)* |
| `hieuphanle04-four` | `v14_herb_s2_200ep_bacon` (744m, 1 att) | \$26,99 | \$3,01 | \$21,36 *(gồm c100 s2)* |
| `wsfourplh10` | `v14_herb_s1_200ep_simgcd` (566m, 2 att) | \$25,31 | \$4,69 | \$20,16 *(gồm in100 s2)* |
| `wsoneplh10` | `v14_herb_s2_200ep_simgcd` (562m, 1 att) | \$21,19 | \$8,81 | \$10,26 |
| `wstwoplh10` | DINO k27 (2 lượt) + Nhóm 22 (2 lượt) + `in100_dino1_orig` (280m, 1 att) | \$21,77 | \$8,23 | \$12,72 |
| `wsthreeplh13` | DINO k28 (`in100/c100 s1`, 2 lượt) | \$25,64 | \$4,36 | \$4,36 |
| `wstwoplh27` | DINO k29 (`in100/c100 s2`, 2 lượt) | \$23,57 | \$6,43 | \$4,64 |
| `wsthreeplh10` | Nhóm 26 (`herb s0 50ep slow + simgcdslow`, 198m + 149m) | \$24,36 | \$5,64 | \$19,74 *(gồm Herb s0 BaCon)* |
| `cyclegan` | `v14_c100ir100_s0_200ep_dino1_orig` (230m, 1 att) | \$4,08 | \$25,92 | \$4,08 |

*Chi phí thực tế các lượt mới trong Bước 15 (~78 USD dự toán) + 2 lượt `BaCon gốc` (~9,1 USD): nằm gọn trong hạn mức, 100% tài khoản còn dư \$3,01–\$25,92 dưới trần \$30.*

### Bản đồ Kaggle (10/10 kernel `COMPLETE`, không dùng `tam15`, `tam21`)

| Kernel | Tài khoản Kaggle | Ref | Nội dung | Kết quả |
|---|---|---|---|---|
| `v14 k23` | `tam08` | `zoroswordsman/v14-pt-k23` | Cars `slow + simgcdslow` (s0–s2, 6 lượt) | COMPLETE (6 npz) |
| `v14 k24` | `tam09` | `namiop/v14-pt-k24` | Aircraft `slow + simgcdslow` (s0–s2, 6 lượt) | COMPLETE (6 npz) |
| `v14 k25` | `tam10` | `usoppsniper/v14-pt-k25` | CUB `slow + simgcdslow` (s0–s2, 6 lượt) | COMPLETE (6 npz) |
| `v12 k6` | `tam11` | `sanjivinsmoker/v12-pt-k6` | SelEx Cars (s0–s2, 3 lượt) | COMPLETE (3 npz) |
| `v12 k7` | `tam12` | `tonytonychopperr/v12-pt-k7` | SelEx Aircraft (s0–s2, 3 lượt) | COMPLETE (3 npz) |
| `v12 k8` | `tam13` | `robinico/v12-pt-k8` | SelEx CUB (s0–s2, 3 lượt) | COMPLETE (3 npz) |
| `v13 k1` | `tam14` | `frankyshipwright/v13-pt-k1` | SelEx smoke test IN100/Herb | COMPLETE PASS (2 npz) |
| `v13 k8` | `tam16` | `jinbehelmsman/v13-pt-k8` | SelEx IN100 (s0–s2, 3 lượt) | COMPLETE (3 npz) |
| `v13 k9` | `tam17` | `mihawkdracule/v13-pt-k9` | SelEx Herbarium (s0–s1, 2 lượt) | COMPLETE (2 npz) |
| `v13 k10` | `tam18` | `nguyeentaam2004/v13-pt-k10` | SelEx Herbarium (s2, 1 lượt) | COMPLETE (1 npz) |

---

## 7. Ý kiến của agent về Bước 15 (Luật L, H, D & các số cần dè dặt)

1. **Chỗ cần dè dặt lớn nhất — DINOv2 đóng băng (`frozen`) + MNG trên ImageNet-100-LT (`90,2` Test / `82,7` `D_U`) đang CAO HƠN MỌI BẢN TRAIN (`BaCon slow 89,4 / 82,2`, `BaCon thường 82,3 / 76,8`)!**
   - Trên ImageNet-100-LT (là tập con của ImageNet vốn nằm trong dữ liệu pretrain của DINOv2!), fine-tune bằng BaCon/SimGCD thực chất làm *hỏng* đặc trưng sẵn có của DINOv2 (nhất là với learning rate cao `0,1`), nên `slow` giúp giữ nguyên được không gian DINOv2 nhưng vẫn thua `frozen` một chút (-0,8 Test / -0,5 `D_U`). Ngược lại trên CIFAR-100-LT IR 100 (`BaCon slow + MNG 84,3/78,7` vs `frozen 79,2/73,3`), Cars (`63,1/60,4` vs `33,7/35,7`), và Herbarium (`61,3` vs `27,9`), việc train tạo khác biệt rất lớn.
   - **Khuyến nghị câu chữ:** khi báo cáo ImageNet-100-LT với DINOv2, nên ghi rõ kết quả `DINOv2 frozen + MNG` để phản biện không bắt bẻ "tại sao backbone học chậm lại tốt hơn trên ImageNet" — và biến nó thành điểm cộng của MNG (MNG cải thiện mạnh ngay cả trên đặc trưng đóng băng lẫn đặc trưng sau fine-tune!).
2. **Về Luật H (Herbarium):**
   - `BaCon 200ep + MNG = 61,3 ± 0,3` rất chắc tay về mặt phương sai (3 seed: `61,6 / 61,1 / 61,2`), nhưng điểm **cần dè dặt** là sự nhảy vọt từ `MNG- (58,4)` lên `MNG (61,3)` là **+2,9 điểm** hoàn toàn nhờ giả định kích thước `Known` (số ảnh Known trong `D_U` ≈ số ảnh trong `D_L`). Phản biện rất có thể hỏi: *"Nếu tỷ lệ Known trong `D_U` lệch khỏi `D_L` thì sao?"* Do đó bắt buộc viết đúng theo Luật H: nêu `61,3` đi liền với giả định, và trình bày luôn `MNG- = 58,4` ngay bên cạnh để minh bạch.
   - Điểm đáng chú ý khác: trên Herbarium `SimGCD 200ep`, `MNG` tăng `Old` mạnh (`58,6 -> 62,9`) nhưng `uFew` lại giảm nhẹ so với `RAW+CW` (`35,1 -> 30,5`), trong khi trên `BaCon 200ep` `uFew` giữ ngang `RAW+CW` (`41,4 vs 42,0`) và tăng mạnh so với `RAW+KM` (`38,9 -> 41,4`) và `SSKM` (`29,8 -> 41,4`).
3. **Về Luật L (tại sao dự báo trượt ở Cars và Herbarium?):**
   - Thước đo 1-NN trên `D_L` đo **mức độ tách lớp ban đầu của DINOv2**, nhưng tốc độ học tối ưu còn phụ thuộc vào **độ chênh lệch phân bố dài đuôi (IR)** và **host cụ thể**: trên Herbarium (IR=46, 683 lớp, rất nhiều lớp chỉ 1–3 ảnh), learning rate lớn làm đầu phân loại và block cuối nhanh overfit lớp lớn, nên `slow` lại có lợi (+3,7 BaCon, +1,1 SimGCD) dù 1-NN chỉ 34,9! Còn trên Cars, `BaCon` và `SimGCD` phản ứng trái dấu (`-1,72` vs `+2,23`). Do đó quyết định **bỏ Luật L** theo luật chốt trước là hoàn toàn đúng và sạch về mặt khoa học.
4. **Về Luật D (DINO ViT-B/16):**
   - Luật D bảo vệ bài báo khỏi lỗi phổ biến là so sánh chéo backbone (DINOv2 vs DINOv1). Khi đi cùng kết luận **G3** ở mục "BaCon gốc" bên dưới, phần so sánh với số công bố DINOv1 nên đặt ở bảng phụ lục hoặc ghi chú minh bạch thay vì lấy làm điểm nhấn chính; điểm nhấn chính của bài nên đặt vào **mức tăng nhất quán của MNG trên cả 3 host (BaCon, SimGCD, SelEx) × 7 tập dữ liệu × 2 backbone (DINOv2 và DINOv1)**.

---

## 8. BaCon gốc (DINO ViT-B/16, 200 epoch, batch 256)

### 8.1. So sánh với số công bố & kết luận G1 / G2 / G3 (`kmeans_tac_gia.csv`)

*Khớp = không thấp hơn mốc công bố quá 1,5 điểm (`>= 82,2` trên IN100; `>= 65,7` trên C100 IR100).*

| Tập dữ liệu | Công bố (BaCon-S) | `dino1` 100 ep (3 seed, `n_init=10`) | `dino1_orig` epoch cuối (`n_init=1` / **`n_init=10`**) | `dino1_orig` epoch tốt nhất (`curve_best`, chẩn đoán) | Kết luận |
|---|---:|---:|---:|---:|---|
| **ImageNet-100-LT** | **83,7** | 79,2 (`RAW+KM` 78,1) | 77,7 / **77,7** *(lệch -6,0)* | **79,2** *(epoch 110, lệch -4,5)* | **G3** |
| **CIFAR-100-LT IR 100** | **67,2** | 63,1 (`RAW+KM` 62,2) | 61,6 / **64,6** *(lệch -2,6)* | **65,3** *(epoch 60, lệch -1,9)* | **G3** |

*(Lưu ý: `curve_best` chỉ dùng để chẩn đoán vì chọn epoch theo Test là rò rỉ; không đưa vào bảng kết quả và không tính MNG ở epoch đó.)*

### 8.2. Đầy đủ `HEAD`, `RAW+KM`, `RAW+CW`, `MNG-`, `MNG` của 2 lượt `dino1_orig` (Test và `D_U`)

| Tập | Split | Cách gom | `All` | `Old` | `New` | `uFew` |
|---|---|---|---:|---:|---:|---:|
| ImageNet-100-LT | Test | `HEAD` | 61,8 | 79,0 | 44,5 | 22,1 |
| ImageNet-100-LT | Test | `RAW+KM` | 77,4 | 80,8 | 74,1 | 65,7 |
| ImageNet-100-LT | Test | `RAW+CW` | 82,0 | 84,5 | 79,4 | 73,1 |
| ImageNet-100-LT | Test | `MNG-` | 81,1 | 85,4 | 76,8 | 66,7 |
| ImageNet-100-LT | Test | **`MNG`** | **82,8** | 86,3 | 79,4 | 72,0 |
| ImageNet-100-LT | `D_U` | `HEAD` | 60,2 | 75,2 | 45,3 | 17,4 |
| ImageNet-100-LT | `D_U` | `RAW+KM` | 61,6 | 67,1 | 56,1 | 30,2 |
| ImageNet-100-LT | `D_U` | `RAW+CW` | 70,9 | 75,9 | 65,9 | 49,2 |
| ImageNet-100-LT | `D_U` | `MNG-` | 74,5 | 77,5 | 71,5 | 60,8 |
| ImageNet-100-LT | `D_U` | **`MNG`** | **75,9** | 86,9 | 64,8 | 48,9 |
| CIFAR-100-LT IR 100 | Test | `HEAD` | 57,2 | 64,1 | 29,3 | 21,0 |
| CIFAR-100-LT IR 100 | Test | `RAW+KM` | 64,1 | 64,3 | 63,1 | 63,5 |
| CIFAR-100-LT IR 100 | Test | `RAW+CW` | 67,2 | 67,5 | 65,9 | 65,0 |
| CIFAR-100-LT IR 100 | Test | `MNG-` | 69,4 | 71,5 | 61,0 | 62,0 |
| CIFAR-100-LT IR 100 | Test | **`MNG`** | **70,3** | 72,1 | 62,8 | 69,8 |
| CIFAR-100-LT IR 100 | `D_U` | `HEAD` | 52,1 | 54,3 | 43,5 | 38,7 |
| CIFAR-100-LT IR 100 | `D_U` | `RAW+KM` | 47,7 | 47,5 | 48,5 | 44,7 |
| CIFAR-100-LT IR 100 | `D_U` | `RAW+CW` | 53,8 | 55,3 | 47,9 | 37,6 |
| CIFAR-100-LT IR 100 | `D_U` | `MNG-` | 59,5 | 61,3 | 52,0 | 35,2 |
| CIFAR-100-LT IR 100 | `D_U` | **`MNG`** | **62,0** | 64,5 | 52,3 | 25,3 |

### 8.3. Đường cong `raw_te_km` theo epoch (20 điểm, cách nhau 10 epoch)

| Epoch | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 | 90 | 100 | 110 | 120 | 130 | 140 | 150 | 160 | 170 | 180 | 190 | 200 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **IN100** | 78,7 | 77,5 | 77,7 | 78,6 | 79,0 | 78,3 | 76,4 | 77,3 | 76,3 | 76,8 | **79,2** | 79,1 | 76,9 | 76,8 | 77,9 | 76,3 | 78,0 | 79,1 | 76,9 | 77,4 |
| **C100 IR100** | 62,4 | 64,0 | 64,3 | 63,5 | 63,9 | **65,3** | 63,9 | 63,7 | 64,2 | 65,1 | 64,0 | 63,7 | 64,1 | 64,9 | 63,5 | 62,8 | 64,4 | 64,9 | 64,9 | 64,1 |

### 8.4. Thời gian, khởi động lại, chi phí và tài khoản

| Lượt | Tài khoản Modal | Thời gian | Khởi động lại (`attempts`) | Chi phí thực tế |
|---|---|---:|---:|---:|
| `v14_in100_s0_200ep_dino1_orig` | `wstwoplh10` | 280,2 phút | 0 (1 attempt) | ~\$5,0 *(trong \$12,72 của `v14`)* |
| `v14_c100ir100_s0_200ep_dino1_orig` | `cyclegan` | 229,9 phút | 0 (1 attempt) | \$4,08 |

### 8.5. Ý kiến của agent về `BaCon gốc`

1. **Những khác biệt với code tác giả vẫn còn trong `train_bacon_v8.py` (đã đối chiếu trực tiếp mã nguồn):**
   - `cl_tail_norm` (final LayerNorm của nhánh contrastive) đang bị **đóng băng** (`requires_grad=False`, `.eval()`, dòng 74–77 `train_bacon_v8.py`), trong khi code tác giả mở gradient cho `norm` cùng block 11.
   - `optimizer_cl` áp `weight_decay=5e-5` đều lên toàn bộ tham số nhánh CL (không gọi `get_params_groups` để miễn weight decay cho bias và LayerNorm như code tác giả).
   - `warmup_teacher_temp_epochs` bị chặn ở `30` (`min(30, ...)`, dòng 395) thay vì `50` ở 200 epoch; ngoài ra chạy `fp16` AMP và dùng ảnh `imagenet100_256` nén lại 256px thay vì ảnh ImageNet gốc full-res.
   - Trên CIFAR-100-LT, `curve_best = 65,3` chỉ còn cách mốc khớp 1,5 điểm đúng 0,4 điểm (và nếu đo đủ 200 epoch thay vì 20 mốc thì rất có thể đã chạm sát 66–67); trong khi trên ImageNet-100-LT `raw_te_km` đi ngang suốt 200 epoch quanh 76,3–79,2 (kể cả `raw_te_orc` chỉ dao động 88,0–88,7), cho thấy nguyên nhân lệch trên IN100 nằm ở chi tiết train nhánh CL (đóng băng `cl_tail_norm`, ảnh 256px, weight decay trên bias/norm) hơn là do thiếu epoch.
2. **Câu chữ so sánh an toàn nhất cho bài báo (theo G3):**
   - Không khẳng định "vượt BaCon công bố" trên ImageNet-100-LT. Ghi rõ trong phần Thiết lập thực nghiệm: *"Khi tái hiện BaCon (DINO ViT-B/16) theo cùng giao thức epoch cuối (không chọn epoch theo Test), độ chính xác k-means trên Test thấp hơn số công bố trong bài gốc (78,1 so với 83,7 trên ImageNet-100-LT; 62,2–64,1 so với 67,2 trên CIFAR-100-LT), ngay cả ở 200 epoch với batch 256. Vì vậy, chúng tôi chỉ báo cáo mức tăng của MNG so với đúng các mô hình tự chạy dưới cùng giao thức và đặc trưng đầu vào."*
