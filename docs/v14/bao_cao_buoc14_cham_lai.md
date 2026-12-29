# Báo cáo Bước 14 — Phần B: Chấm lại toàn bộ lượt cũ bằng MNG (`bao_cao_buoc14_cham_lai.md`)

Ngày hoàn thành: 25/12/2026 (~19:21 +07:00)  
Thư mục làm việc: `D:\gcd-hosts\Ke_hoach_y_tuong_1_2\v14`  
Thiết bị chấm: CPU (`CUDA_VISIBLE_DEVICES=-1`), nguồn gốc: [report_mng.md](file:///D:/gcd-hosts/Ke_hoach_y_tuong_1_2/v14/report_mng/report_mng.md) (đã bao gồm đủ 3 seed Herbarium gốc `v13 k5, k6, k7`).

---

## 1. Tóm tắt kết quả luật G (đặt trước khi chạy)

- **G1 (tập lệch cao — ImageNet-100-LT IR 213, CIFAR-100-LT IR 100 & IR 50, Herbarium 19 IR 46):** **`PASS`** (`D_U`: `+6.68`, `+5.21`, `+5.93`, `+5.10`; `Test`: `+3.57`, `+5.30`, `+3.84`).
- **G2 (fine-grained — Aircraft, Cars, CUB, IR 10):** **`PASS`** (`D_U`: `+2.36`, `+5.20`, `+3.19`; `Test`: `+3.11`, `+5.33`, `+4.20`).
- **G3a (`Few`, đuôi 1/3 lớp ít ảnh nhất tính trên mọi lớp):** **`PASS` trên cả 7/7 tập.**
- **G3b (`uFew`, 1/3 lớp Novel hiếm nhất):** **Đạt trên 3/7 tập** (`ImageNet-100-LT`, `Herbarium 19 (+3.5)`, `Cars (+4.1 / +3.9)`); **không đạt** trên `CIFAR-100-LT IR 100` (`D_U −13.9 / Test −7.1`), `CIFAR-100-LT IR 50` (`D_U −9.5 / Test +2.7`), `Aircraft` (`D_U −2.1 / Test +1.3`), và `CUB` (`D_U −5.8 / Test −0.8`).
- **G4 (`MNG-` không biết kích thước lớp & `MNG-ind` không gom cụm Test):** **`PASS` trên cả 6/6 tập có Test riêng** (được viết cả `"better on Test"` lẫn `"better inductively"` cho cả 6 tập).

---

## 2. Ba điều tự kiểm của agent (mục B)

1. **Không dùng nhãn `D_U` hay nhãn `Test` trong `mng_group.py`:** **ĐẠT** — đã kiểm tra trực tiếp toàn bộ 184 dòng [mng_group.py](file:///D:/gcd-hosts/Ke_hoach_y_tuong_1_2/v14/mng_group.py); hàm `mng_groups(xl, yl, x, num_known, num_classes, micro, balanced=False, size_check=True, device="cpu")` (dòng 150–172) chỉ nhận `(xl, yl)` của `D_L` và đặc trưng `x` của tập cần gom, tuyệt đối không nhận nhãn `D_U` hay `Test`.
2. **Đảo thứ tự ảnh của `D_U` rồi chạy lại một lượt:** **ĐẠT** — chạy trên `v13_in100_s0_100ep_bacon` (`D_U`, trung bình 3 seed gom cụm `0, 1, 2`, hoán vị ngẫu nhiên với seed `12345`): gốc `77.03` (`[77.52, 76.41, 77.15]`) so với đảo thứ tự `77.44` (`[77.34, 77.33, 77.64]`), lệch **`0.41` điểm** (≤ `1.5`).
3. **Điểm `k-means` (`RAW+KM`) và `Cap-Ward` (`RAW+CW`) khớp bảng cũ:** **ĐẠT** — đối chiếu `report_mng\scores_cache.csv` với `..\v11\report_r11\scores_cache.csv` trên cả 3 lượt cũ (`v8f_cars_s0_100ep_bacon`, `v9_cars_s0_100ep_pt9_w30l`, `v10_c100_s0_100ep_bacon`, cả `D_U` lẫn `Test`, 12/12 ô): **chênh lệch `+0.00` ở 12/12 ô** (ví dụ `v8f_cars_s0_100ep_bacon`: `D_U KM 49.60 / CW 52.12`, `Test KM 54.85 / CW 57.11`; `v10_c100_s0_100ep_bacon`: `D_U KM 58.45 / CW 66.25`, `Test KM 72.67 / CW 74.75`).

---

## 3. Các bảng nguyên văn từ `report_mng\report_mng.md`

### All, D_U
| set | features of | runs | HEAD | RAW+KM | SSKM | RAW+CW | MNG- | MNG | MNG - best old | MNG - k-means |
|---|---|---|---|---|---|---|---|---|---|---|
| ImageNet-100-LT (IR 213) | BaCon | 3 | 56.8 | 65.3 | 67.4 | 71.3 | 74.4 | 76.8 | +5.5 | +11.5 |
| ImageNet-100-LT (IR 213) | SimGCD | 3 | 53.3 | 54.3 | 56.1 | 54.2 | 60.7 | 64.2 | +8.0 | +9.8 |
| ImageNet-100-LT (IR 213) | BaCon, 50 epochs | 1 | 53.9 | 66.7 | 67.9 | 74.7 | 76.4 | 77.8 | +3.1 | +11.1 |
| ImageNet-100-LT (IR 213) | BaCon slow, 50 epochs | 1 | 63.0 | 66.9 | 72.1 | 77.8 | 79.4 | 82.7 | +4.9 | +15.8 |
| ImageNet-100-LT (IR 213) | SimGCD, 50 epochs | 1 | 56.3 | 58.8 | 58.6 | 59.4 | 65.9 | 70.6 | +11.2 | +11.9 |
| ImageNet-100-LT (IR 213) | SimGCD slow, 50 epochs | 1 | 58.4 | 63.5 | 63.6 | 68.2 | 73.5 | 79.3 | +11.2 | +15.8 |
| ImageNet-100-LT (IR 213) | BaCon, authors' script | 1 | 57.4 | 65.2 | 66.3 | 70.8 | 75.9 | 77.4 | +6.6 | +12.2 |
| ImageNet-100-LT (IR 213) | DINOv2 frozen | 1 | - | 65.9 | 72.9 | 74.1 | 79.5 | 82.7 | +8.6 | +16.8 |
| CIFAR-100-LT (IR 100) | SelEx | 1 | 1.0 | 54.7 | 64.8 | 63.1 | 65.8 | 70.0 | +5.2 | +15.4 |
| CIFAR-100-LT (IR 100) | DINOv2 frozen | 1 | - | 46.5 | 65.3 | 55.4 | 69.4 | 73.3 | +7.9 | +26.8 |
| CIFAR-100-LT (IR 50) | BaCon | 3 | 59.3 | 59.0 | 67.4 | 66.7 | 70.8 | 74.0 | +6.5 | +15.0 |
| CIFAR-100-LT (IR 50) | BaCon + pt9_w30l | 3 | 59.6 | 62.2 | 69.1 | 68.7 | 70.1 | 71.3 | +2.2 | +9.1 |
| CIFAR-100-LT (IR 50) | BaCon + pt11_free | 3 | 58.8 | 65.9 | 71.4 | 71.5 | 72.5 | 72.4 | +0.9 | +6.6 |
| CIFAR-100-LT (IR 50) | SelEx | 1 | 1.0 | 59.4 | 68.3 | 68.6 | 70.9 | 73.6 | +5.0 | +14.2 |
| CIFAR-100-LT (IR 50) | DINOv2 frozen | 1 | - | 48.2 | 68.7 | 60.2 | 76.4 | 78.1 | +9.4 | +29.9 |
| Herbarium 19 (IR 46) | BaCon | 3 | 31.5 | 37.8 | 45.7 | 42.6 | 48.9 | 51.2 | +5.5 | +13.4 |
| Herbarium 19 (IR 46) | SimGCD | 3 | 37.7 | 43.9 | 45.3 | 47.0 | 48.6 | 51.7 | +4.7 | +7.8 |
| Herbarium 19 (IR 46) | DINOv2 frozen | 1 | - | 19.9 | 24.9 | 21.0 | 26.9 | 27.6 | +2.7 | +7.7 |
| Aircraft (IR 10) | BaCon | 5 | 41.5 | 44.4 | 46.1 | 44.2 | 48.6 | 49.5 | +3.4 | +5.1 |
| Aircraft (IR 10) | BaCon + pt9_w30l | 5 | 41.9 | 44.9 | 45.5 | 46.8 | 47.6 | 48.4 | +1.6 | +3.5 |
| Aircraft (IR 10) | SimGCD | 3 | 44.1 | 44.0 | 45.4 | 44.9 | 45.9 | 46.7 | +1.3 | +2.7 |
| Aircraft (IR 10) | BaCon + pt11_free | 3 | 42.2 | 44.8 | 46.3 | 45.3 | 47.4 | 47.6 | +1.3 | +2.8 |
| Cars (IR 10) | BaCon | 5 | 36.0 | 48.2 | 53.0 | 51.8 | 59.4 | 60.4 | +7.4 | +12.2 |
| Cars (IR 10) | BaCon + pt9_w30l | 5 | 35.8 | 52.4 | 55.8 | 57.2 | 57.0 | 58.2 | +1.0 | +5.8 |
| Cars (IR 10) | SimGCD | 3 | 55.0 | 51.4 | 55.5 | 55.2 | 57.5 | 58.6 | +3.1 | +7.2 |
| Cars (IR 10) | BaCon + pt11_free | 3 | 36.1 | 55.9 | 57.7 | 59.7 | 60.4 | 60.2 | +0.6 | +4.4 |
| Cars (IR 10) | DINOv2 frozen | 1 | - | 29.3 | 31.7 | 28.9 | 35.3 | 35.7 | +4.0 | +6.4 |
| CUB (IR 10) | BaCon | 5 | 36.1 | 57.9 | 55.6 | 60.4 | 65.0 | 65.5 | +5.1 | +7.5 |
| CUB (IR 10) | BaCon + pt9_w30l | 5 | 35.9 | 61.2 | 62.6 | 65.6 | 65.6 | 65.9 | +0.3 | +4.7 |
| CUB (IR 10) | SimGCD | 3 | 52.4 | 59.2 | 58.3 | 62.1 | 61.6 | 62.9 | +0.8 | +3.7 |
| CUB (IR 10) | BaCon + pt11_free | 3 | 36.9 | 62.6 | 60.7 | 64.7 | 66.4 | 66.5 | +1.8 | +3.9 |

### All, Test
| set | features of | runs | HEAD | RAW+KM | SSKM | RAW+CW | MNG- | MNG | MNG-ind | MNG - best old | MNG - k-means |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ImageNet-100-LT (IR 213) | BaCon | 3 | 60.3 | 77.5 | 73.7 | 79.9 | 81.9 | 82.3 | 77.9 | +2.5 | +4.8 |
| ImageNet-100-LT (IR 213) | SimGCD | 3 | 56.6 | 66.2 | 63.8 | 63.9 | 71.2 | 73.6 | 67.0 | +7.4 | +7.4 |
| ImageNet-100-LT (IR 213) | BaCon, 50 epochs | 1 | 57.2 | 76.9 | 75.0 | 80.1 | 81.4 | 81.4 | 78.4 | +1.3 | +4.5 |
| ImageNet-100-LT (IR 213) | BaCon slow, 50 epochs | 1 | 64.2 | 84.4 | 79.1 | 89.1 | 88.3 | 90.1 | 84.1 | +1.0 | +5.7 |
| ImageNet-100-LT (IR 213) | SimGCD, 50 epochs | 1 | 58.8 | 72.5 | 70.0 | 73.9 | 76.2 | 78.0 | 73.2 | +4.1 | +5.5 |
| ImageNet-100-LT (IR 213) | SimGCD slow, 50 epochs | 1 | 63.9 | 80.7 | 72.7 | 84.3 | 83.1 | 83.3 | 80.5 | -1.0 | +2.7 |
| ImageNet-100-LT (IR 213) | BaCon, authors' script | 1 | 62.7 | 78.2 | 78.2 | 81.7 | 82.7 | 82.6 | 79.1 | +0.9 | +4.4 |
| ImageNet-100-LT (IR 213) | DINOv2 frozen | 1 | - | 82.6 | 81.3 | 83.4 | 85.4 | 90.2 | 83.4 | +6.8 | +7.6 |
| CIFAR-100-LT (IR 100) | SelEx | 1 | 1.0 | 71.0 | 70.3 | 72.2 | 75.1 | 77.5 | 72.8 | +5.3 | +6.5 |
| CIFAR-100-LT (IR 100) | DINOv2 frozen | 1 | - | 70.5 | 71.1 | 72.7 | 77.4 | 79.2 | 75.3 | +6.4 | +8.7 |
| CIFAR-100-LT (IR 50) | BaCon | 3 | 65.7 | 73.2 | 71.6 | 74.9 | 77.6 | 79.1 | 75.9 | +4.1 | +5.9 |
| CIFAR-100-LT (IR 50) | BaCon + pt9_w30l | 3 | 65.1 | 72.7 | 72.8 | 74.4 | 75.1 | 76.4 | 72.0 | +1.9 | +3.7 |
| CIFAR-100-LT (IR 50) | BaCon + pt11_free | 3 | 64.0 | 73.1 | 72.9 | 75.0 | 75.8 | 76.9 | 72.8 | +1.9 | +3.8 |
| CIFAR-100-LT (IR 50) | SelEx | 1 | 1.0 | 72.9 | 70.4 | 76.0 | 77.4 | 79.6 | 75.8 | +3.6 | +6.7 |
| CIFAR-100-LT (IR 50) | DINOv2 frozen | 1 | - | 70.5 | 72.6 | 72.8 | 77.7 | 79.7 | 77.6 | +6.9 | +9.2 |
| Aircraft (IR 10) | BaCon | 5 | 42.9 | 47.2 | 45.8 | 45.3 | 49.6 | 51.0 | 49.0 | +3.9 | +3.9 |
| Aircraft (IR 10) | BaCon + pt9_w30l | 5 | 43.8 | 47.0 | 46.3 | 47.8 | 49.1 | 50.3 | 47.7 | +2.5 | +3.3 |
| Aircraft (IR 10) | SimGCD | 3 | 45.6 | 47.7 | 47.0 | 48.3 | 49.9 | 50.3 | 47.9 | +2.0 | +2.6 |
| Aircraft (IR 10) | BaCon + pt11_free | 3 | 43.6 | 46.4 | 45.4 | 46.4 | 48.8 | 49.9 | 48.0 | +3.4 | +3.4 |
| Cars (IR 10) | BaCon | 5 | 38.5 | 55.2 | 53.8 | 56.3 | 61.8 | 63.1 | 57.0 | +6.8 | +7.9 |
| Cars (IR 10) | BaCon + pt9_w30l | 5 | 38.5 | 60.5 | 58.3 | 61.9 | 63.5 | 64.5 | 56.3 | +2.6 | +4.1 |
| Cars (IR 10) | SimGCD | 3 | 54.6 | 57.2 | 55.9 | 59.5 | 63.1 | 63.4 | 55.9 | +3.9 | +6.2 |
| Cars (IR 10) | BaCon + pt11_free | 3 | 38.0 | 62.3 | 59.8 | 63.4 | 65.5 | 66.5 | 59.7 | +3.0 | +4.2 |
| Cars (IR 10) | DINOv2 frozen | 1 | - | 27.1 | 26.9 | 27.7 | 33.6 | 33.7 | 28.1 | +6.1 | +6.7 |
| CUB (IR 10) | BaCon | 5 | 39.3 | 65.5 | 61.8 | 68.3 | 70.3 | 72.7 | 65.1 | +4.4 | +7.2 |
| CUB (IR 10) | BaCon + pt9_w30l | 5 | 39.7 | 69.2 | 65.7 | 70.8 | 71.7 | 73.1 | 65.0 | +2.3 | +3.8 |
| CUB (IR 10) | SimGCD | 3 | 54.0 | 66.6 | 62.7 | 67.6 | 69.8 | 71.3 | 62.7 | +3.8 | +4.7 |
| CUB (IR 10) | BaCon + pt11_free | 3 | 40.0 | 67.2 | 63.9 | 68.7 | 70.7 | 71.9 | 66.4 | +3.2 | +4.7 |

### Rule G (plain hosts, without the four runs used for choosing)
G1 high imbalance: **PASS**   G2 fine-grained: **PASS**

| set | split | MNG - best old, mean over hosts | each host |
|---|---|---|---|
| ImageNet-100-LT (IR 213) | D_U | +6.68 | BaCon +5.5; SimGCD +8.0; BaCon, authors' script +6.6 |
| ImageNet-100-LT (IR 213) | Test | +3.57 | BaCon +2.5; SimGCD +7.4; BaCon, authors' script +0.9 |
| CIFAR-100-LT (IR 100) | D_U | +5.21 | SelEx +5.2 |
| CIFAR-100-LT (IR 100) | Test | +5.30 | SelEx +5.3 |
| CIFAR-100-LT (IR 50) | D_U | +5.93 | BaCon +6.9; SelEx +5.0 |
| CIFAR-100-LT (IR 50) | Test | +3.84 | BaCon +4.0; SelEx +3.6 |
| Herbarium 19 (IR 46) | D_U | +5.10 | BaCon +5.5; SimGCD +4.7 |
| Aircraft (IR 10) | D_U | +2.36 | BaCon +3.4; SimGCD +1.3 |
| Aircraft (IR 10) | Test | +3.11 | BaCon +4.2; SimGCD +2.0 |
| Cars (IR 10) | D_U | +5.20 | BaCon +7.3; SimGCD +3.1 |
| Cars (IR 10) | Test | +5.33 | BaCon +6.8; SimGCD +3.9 |
| CUB (IR 10) | D_U | +3.19 | BaCon +5.6; SimGCD +0.8 |
| CUB (IR 10) | Test | +4.20 | BaCon +4.6; SimGCD +3.8 |

### Rule G4 (class sizes not told, and Test not clustered)
MNG- knows nothing about class sizes. The columns 'ind' put every Test image to the nearest group centre found on D_U, the same way for all four; HEAD does not cluster Test either.  
May write 'better on Test' for: ImageNet-100-LT (IR 213), CIFAR-100-LT (IR 100), CIFAR-100-LT (IR 50), Aircraft (IR 10), Cars (IR 10), CUB (IR 10)  
May write 'better inductively' for: ImageNet-100-LT (IR 213), CIFAR-100-LT (IR 100), CIFAR-100-LT (IR 50), Aircraft (IR 10), Cars (IR 10), CUB (IR 10)

| set | features of | MNG- minus best old, D_U | MNG- minus best old, Test | MNG minus best old, D_U | MNG minus best old, Test | Test HEAD | Test RAW+KM-ind | Test SSKM-ind | Test RAW+CW-ind | Test MNG-ind | MNG-ind minus the best of the other four |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ImageNet-100-LT (IR 213) | BaCon | +3.1 | +2.0 | +5.5 | +2.5 | 60.3 | 66.6 | 68.9 | 72.7 | 77.9 | +5.1 |
| ImageNet-100-LT (IR 213) | SimGCD | +4.6 | +5.0 | +8.0 | +7.4 | 56.6 | 58.6 | 59.9 | 57.9 | 67.0 | +7.1 |
| ImageNet-100-LT (IR 213) | BaCon, 50 epochs | +1.7 | +1.3 | +3.1 | +1.3 | 57.2 | 67.7 | 68.8 | 75.3 | 78.4 | +3.0 |
| ImageNet-100-LT (IR 213) | BaCon slow, 50 epochs | +1.7 | -0.8 | +4.9 | +1.0 | 64.2 | 68.3 | 73.0 | 79.4 | 84.1 | +4.7 |
| ImageNet-100-LT (IR 213) | SimGCD, 50 epochs | +6.5 | +2.3 | +11.2 | +4.1 | 58.8 | 62.6 | 62.5 | 63.2 | 73.2 | +10.1 |
| ImageNet-100-LT (IR 213) | SimGCD slow, 50 epochs | +5.3 | -1.2 | +11.2 | -1.0 | 63.9 | 67.5 | 66.6 | 71.4 | 80.5 | +9.2 |
| ImageNet-100-LT (IR 213) | BaCon, authors' script | +5.1 | +1.0 | +6.6 | +0.9 | 62.7 | 66.6 | 68.9 | 72.2 | 79.1 | +6.9 |
| ImageNet-100-LT (IR 213) | DINOv2 frozen | +5.5 | +2.0 | +8.6 | +6.8 | - | 67.6 | 72.9 | 76.5 | 83.4 | +6.9 |
| CIFAR-100-LT (IR 100) | SelEx | +0.9 | +2.9 | +5.2 | +5.3 | 1.0 | 56.0 | 65.3 | 64.2 | 72.8 | +7.5 |
| CIFAR-100-LT (IR 100) | DINOv2 frozen | +4.1 | +4.6 | +7.9 | +6.4 | - | 46.9 | 63.6 | 57.3 | 75.3 | +11.7 |
| CIFAR-100-LT (IR 50) | BaCon | +3.4 | +2.7 | +6.5 | +4.1 | 65.7 | 60.1 | 68.3 | 67.5 | 75.9 | +7.5 |
| CIFAR-100-LT (IR 50) | BaCon + pt9_w30l | +1.1 | +0.6 | +2.2 | +1.9 | 65.1 | 62.5 | 68.3 | 66.0 | 72.0 | +3.6 |
| CIFAR-100-LT (IR 50) | BaCon + pt11_free | +1.0 | +0.8 | +0.9 | +1.9 | 64.0 | 65.8 | 71.6 | 71.4 | 72.8 | +1.2 |
| CIFAR-100-LT (IR 50) | SelEx | +2.3 | +1.5 | +5.0 | +3.6 | 1.0 | 60.8 | 69.3 | 70.0 | 75.8 | +5.8 |
| CIFAR-100-LT (IR 50) | DINOv2 frozen | +7.7 | +4.9 | +9.4 | +6.9 | - | 49.5 | 66.5 | 61.7 | 77.6 | +11.2 |
| Aircraft (IR 10) | BaCon | +2.5 | +2.4 | +3.4 | +3.9 | 42.9 | 42.7 | 45.0 | 42.8 | 49.0 | +4.0 |
| Aircraft (IR 10) | BaCon + pt9_w30l | +0.8 | +1.3 | +1.6 | +2.5 | 43.8 | 43.5 | 44.9 | 45.7 | 47.7 | +2.1 |
| Aircraft (IR 10) | SimGCD | +0.5 | +1.5 | +1.3 | +2.0 | 45.6 | 43.5 | 46.5 | 45.4 | 47.9 | +1.5 |
| Aircraft (IR 10) | BaCon + pt11_free | +1.0 | +2.4 | +1.3 | +3.4 | 43.6 | 44.3 | 45.7 | 44.9 | 48.0 | +2.3 |
| Cars (IR 10) | BaCon | +6.4 | +5.5 | +7.4 | +6.8 | 38.5 | 44.9 | 49.7 | 48.4 | 57.0 | +7.2 |
| Cars (IR 10) | BaCon + pt9_w30l | -0.3 | +1.6 | +1.0 | +2.6 | 38.5 | 49.7 | 52.9 | 54.2 | 56.3 | +2.2 |
| Cars (IR 10) | SimGCD | +2.0 | +3.5 | +3.1 | +3.9 | 54.6 | 48.4 | 52.4 | 52.7 | 55.9 | +1.3 |
| Cars (IR 10) | BaCon + pt11_free | +0.7 | +2.0 | +0.6 | +3.0 | 38.0 | 53.5 | 56.2 | 56.9 | 59.7 | +2.8 |
| Cars (IR 10) | DINOv2 frozen | +3.6 | +5.9 | +4.0 | +6.1 | - | 22.5 | 24.8 | 23.1 | 28.1 | +3.4 |
| CUB (IR 10) | BaCon | +4.6 | +2.0 | +5.1 | +4.4 | 39.3 | 57.7 | 56.0 | 59.5 | 65.1 | +5.6 |
| CUB (IR 10) | BaCon + pt9_w30l | +0.0 | +0.9 | +0.3 | +2.3 | 39.7 | 60.0 | 61.2 | 64.1 | 65.0 | +0.9 |
| CUB (IR 10) | SimGCD | -0.6 | +2.2 | +0.8 | +3.8 | 54.0 | 58.7 | 58.4 | 61.0 | 62.7 | +1.8 |
| CUB (IR 10) | BaCon + pt11_free | +1.8 | +2.0 | +1.8 | +3.2 | 40.0 | 61.6 | 60.4 | 63.9 | 66.4 | +2.5 |

### Where the gain comes from (MNG minus the old scorer with the best All, plain hosts; for N->K, N->N' and starved, lower is better)
G3b, may write 'helps the rare Novel classes' for: ImageNet-100-LT (IR 213), Herbarium 19 (IR 46), Cars (IR 10)

| set | split | All | Old | New | uFew | N->K | N->N' | starved |
|---|---|---|---|---|---|---|---|---|
| ImageNet-100-LT (IR 213) | D_U | +6.7 | +8.3 | +5.1 | +7.1 | -7.4 | -8.2 | -5.1 |
| ImageNet-100-LT (IR 213) | Test | +3.6 | +2.1 | +5.0 | +0.8 | -3.1 | -1.9 | -1.4 |
| CIFAR-100-LT (IR 100) | D_U | +5.2 | +6.9 | -1.6 | -13.9 | -4.5 | -2.0 | +0.0 |
| CIFAR-100-LT (IR 100) | Test | +5.3 | +4.6 | +8.0 | -7.1 | -6.7 | -1.3 | -18.3 |
| CIFAR-100-LT (IR 50) | D_U | +5.8 | +6.6 | +2.3 | -9.5 | -12.8 | +0.8 | -0.3 |
| CIFAR-100-LT (IR 50) | Test | +3.9 | +3.1 | +7.2 | +2.7 | -6.9 | -0.4 | -10.3 |
| Herbarium 19 (IR 46) | D_U | +5.1 | +7.4 | +2.8 | +3.5 | -2.5 | -4.4 | -3.4 |
| Aircraft (IR 10) | D_U | +2.4 | +4.6 | +0.2 | -2.1 | -0.7 | +1.2 | -1.1 |
| Aircraft (IR 10) | Test | +2.9 | +3.9 | +1.9 | +1.3 | -2.0 | +0.2 | -4.2 |
| Cars (IR 10) | D_U | +5.3 | +5.2 | +5.3 | +4.1 | -1.4 | -3.0 | -4.6 |
| Cars (IR 10) | Test | +5.3 | +6.4 | +4.2 | +3.9 | -1.3 | -2.7 | -3.7 |
| CUB (IR 10) | D_U | +2.9 | +7.7 | -1.8 | -5.8 | +2.7 | -0.1 | -0.2 |
| CUB (IR 10) | Test | +4.1 | +4.6 | +3.6 | -0.8 | -1.6 | -2.0 | -5.1 |

### The tail over all classes (Few = smallest third of all classes, Known and Novel; Std = spread over classes, lower is better)
G3a, may write 'helps the tail classes' for: ImageNet-100-LT (IR 213), CIFAR-100-LT (IR 100), CIFAR-100-LT (IR 50), Herbarium 19 (IR 46), Aircraft (IR 10), Cars (IR 10), CUB (IR 10)

| set | split | features of | Few HEAD | Few RAW+KM | Few SSKM | Few RAW+CW | Few MNG | Few, MNG - best old | Many RAW+KM | Many RAW+CW | Many MNG | Med RAW+KM | Med RAW+CW | Med MNG | Std RAW+KM | Std RAW+CW | Std MNG |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ImageNet-100-LT (IR 213) | D_U | BaCon | 29.6 | 33.7 | 45.5 | 48.1 | 63.4 | +15.3 | 81.8 | 84.8 | 87.7 | 80.0 | 80.9 | 79.2 | 38.2 | 35.4 | 30.3 |
| ImageNet-100-LT (IR 213) | D_U | SimGCD | 23.9 | 26.2 | 30.7 | 24.9 | 48.7 | +18.0 | 66.6 | 66.4 | 70.6 | 69.6 | 70.6 | 72.9 | 39.8 | 40.2 | 35.3 |
| ImageNet-100-LT (IR 213) | D_U | BaCon, 50 epochs | 21.6 | 34.2 | 41.8 | 50.2 | 61.2 | +11.0 | 85.3 | 90.0 | 90.2 | 80.2 | 83.7 | 81.9 | 37.5 | 33.0 | 30.2 |
| ImageNet-100-LT (IR 213) | D_U | BaCon slow, 50 epochs | 37.3 | 32.8 | 50.7 | 56.8 | 69.0 | +12.3 | 83.0 | 88.0 | 91.6 | 84.4 | 88.3 | 87.2 | 39.7 | 32.7 | 28.9 |
| ImageNet-100-LT (IR 213) | D_U | SimGCD, 50 epochs | 25.7 | 30.4 | 29.5 | 28.4 | 49.7 | +19.3 | 72.2 | 71.7 | 79.6 | 73.3 | 77.5 | 82.2 | 38.9 | 39.6 | 32.5 |
| ImageNet-100-LT (IR 213) | D_U | SimGCD slow, 50 epochs | 33.7 | 31.3 | 35.5 | 35.8 | 63.7 | +27.9 | 79.3 | 79.8 | 85.0 | 79.6 | 88.3 | 89.0 | 40.0 | 38.2 | 29.6 |
| ImageNet-100-LT (IR 213) | D_U | BaCon, authors' script | 30.4 | 37.8 | 46.3 | 53.0 | 65.0 | +12.0 | 81.0 | 83.7 | 89.2 | 76.4 | 75.6 | 77.9 | 38.5 | 35.3 | 29.2 |
| ImageNet-100-LT (IR 213) | D_U | DINOv2 frozen | - | 39.9 | 50.4 | 51.7 | 69.0 | +17.3 | 75.4 | 83.2 | 89.5 | 81.8 | 86.9 | 89.3 | 38.0 | 32.7 | 28.3 |
| CIFAR-100-LT (IR 100) | D_U | SelEx | 0.0 | 19.3 | 34.4 | 31.6 | 42.4 | +7.9 | 71.4 | 79.9 | 84.8 | 72.9 | 77.4 | 82.6 | 38.5 | 37.0 | 32.0 |
| CIFAR-100-LT (IR 100) | D_U | DINOv2 frozen | - | 20.8 | 45.0 | 27.1 | 53.7 | +8.7 | 57.2 | 70.5 | 84.9 | 61.1 | 68.3 | 81.0 | 34.5 | 33.7 | 30.6 |
| CIFAR-100-LT (IR 50) | D_U | BaCon | 27.8 | 28.8 | 41.8 | 40.4 | 54.1 | +12.2 | 70.8 | 77.2 | 80.6 | 76.8 | 82.2 | 86.8 | 36.5 | 32.5 | 27.0 |
| CIFAR-100-LT (IR 50) | D_U | BaCon + pt9_w30l | 27.7 | 28.5 | 46.4 | 46.2 | 52.1 | +5.7 | 75.7 | 75.7 | 77.2 | 81.9 | 83.8 | 84.3 | 36.8 | 32.0 | 29.9 |
| CIFAR-100-LT (IR 50) | D_U | BaCon + pt11_free | 23.7 | 36.6 | 52.1 | 49.9 | 52.8 | +0.7 | 78.5 | 81.4 | 83.6 | 82.0 | 82.8 | 80.6 | 33.8 | 29.8 | 29.5 |
| CIFAR-100-LT (IR 50) | D_U | SelEx | 0.0 | 28.4 | 46.3 | 44.8 | 55.5 | +9.2 | 74.3 | 80.6 | 83.4 | 74.9 | 80.1 | 81.7 | 36.4 | 31.2 | 26.6 |
| CIFAR-100-LT (IR 50) | D_U | DINOv2 frozen | - | 20.8 | 54.9 | 37.2 | 67.7 | +12.8 | 59.2 | 71.1 | 84.1 | 64.0 | 71.9 | 82.4 | 34.8 | 32.0 | 25.0 |
| Herbarium 19 (IR 46) | D_U | BaCon | 14.4 | 30.5 | 36.7 | 36.2 | 45.0 | +8.3 | 44.6 | 52.3 | 59.6 | 38.4 | 39.4 | 49.1 | 27.5 | 28.9 | 30.1 |
| Herbarium 19 (IR 46) | D_U | SimGCD | 19.3 | 33.3 | 32.6 | 36.8 | 40.5 | +3.7 | 51.1 | 57.1 | 62.2 | 47.4 | 47.0 | 52.4 | 30.1 | 31.3 | 30.8 |
| Herbarium 19 (IR 46) | D_U | DINOv2 frozen | - | 19.1 | 20.1 | 20.6 | 24.8 | +4.3 | 20.6 | 22.5 | 32.0 | 19.9 | 20.0 | 26.0 | 16.8 | 18.9 | 24.4 |
| Aircraft (IR 10) | D_U | BaCon | 16.6 | 24.8 | 29.5 | 27.0 | 33.3 | +3.9 | 60.2 | 60.4 | 65.7 | 48.1 | 45.1 | 49.6 | 31.5 | 33.6 | 31.7 |
| Aircraft (IR 10) | D_U | BaCon + pt9_w30l | 19.8 | 27.0 | 29.2 | 32.1 | 33.0 | +0.9 | 60.8 | 60.9 | 62.9 | 46.9 | 47.4 | 49.5 | 32.6 | 31.7 | 31.2 |
| Aircraft (IR 10) | D_U | SimGCD | 31.9 | 27.4 | 31.2 | 27.5 | 32.1 | +0.2 | 54.1 | 56.6 | 56.8 | 50.3 | 50.5 | 51.2 | 28.2 | 29.4 | 28.3 |
| Aircraft (IR 10) | D_U | BaCon + pt11_free | 18.2 | 25.7 | 29.6 | 28.8 | 30.0 | +0.4 | 60.9 | 61.8 | 64.5 | 47.6 | 45.2 | 48.4 | 32.9 | 33.3 | 32.0 |
| Cars (IR 10) | D_U | BaCon | 18.9 | 30.6 | 36.9 | 36.5 | 41.9 | +5.0 | 59.8 | 63.7 | 71.0 | 54.1 | 55.2 | 68.2 | 31.5 | 34.4 | 32.7 |
| Cars (IR 10) | D_U | BaCon + pt9_w30l | 18.6 | 31.1 | 38.9 | 41.3 | 42.0 | +0.7 | 66.8 | 66.3 | 67.5 | 59.3 | 64.0 | 64.9 | 34.4 | 32.8 | 33.0 |
| Cars (IR 10) | D_U | SimGCD | 38.0 | 32.5 | 38.6 | 36.3 | 40.2 | +1.6 | 62.1 | 67.1 | 68.0 | 59.3 | 62.2 | 67.3 | 32.2 | 32.7 | 32.5 |
| Cars (IR 10) | D_U | BaCon + pt11_free | 19.1 | 32.1 | 39.2 | 42.6 | 43.0 | +0.5 | 71.1 | 72.0 | 70.7 | 64.3 | 64.3 | 66.9 | 35.1 | 34.7 | 33.2 |
| Cars (IR 10) | D_U | DINOv2 frozen | - | 24.5 | 23.7 | 21.5 | 28.8 | +4.3 | 33.8 | 35.7 | 40.0 | 29.7 | 29.6 | 38.3 | 21.5 | 25.9 | 26.4 |
| CUB (IR 10) | D_U | BaCon | 17.8 | 42.3 | 40.0 | 46.8 | 50.2 | +3.4 | 71.1 | 75.6 | 78.1 | 60.3 | 58.7 | 68.0 | 36.1 | 38.8 | 35.4 |
| CUB (IR 10) | D_U | BaCon + pt9_w30l | 18.5 | 42.7 | 48.5 | 54.5 | 50.7 | -3.8 | 76.5 | 76.0 | 77.1 | 64.3 | 66.2 | 69.8 | 36.9 | 35.0 | 35.1 |
| CUB (IR 10) | D_U | SimGCD | 17.7 | 39.3 | 38.5 | 42.7 | 45.5 | +2.8 | 71.3 | 74.9 | 71.3 | 66.9 | 68.6 | 71.8 | 35.8 | 36.6 | 35.7 |
| CUB (IR 10) | D_U | BaCon + pt11_free | 21.1 | 46.9 | 44.4 | 53.0 | 52.4 | -0.6 | 76.6 | 77.3 | 78.0 | 64.3 | 63.7 | 69.0 | 36.9 | 37.1 | 35.6 |
| ImageNet-100-LT (IR 213) | Test | BaCon | 45.2 | 67.3 | 63.1 | 70.6 | 74.1 | +3.5 | 89.2 | 89.5 | 91.6 | 76.2 | 79.5 | 81.3 | 29.2 | 26.1 | 24.9 |
| ImageNet-100-LT (IR 213) | Test | SimGCD | 45.9 | 59.2 | 56.0 | 52.5 | 63.8 | +4.6 | 70.0 | 68.7 | 76.5 | 69.2 | 70.5 | 80.2 | 34.5 | 36.5 | 29.0 |
| ImageNet-100-LT (IR 213) | Test | BaCon, 50 epochs | 44.5 | 63.9 | 64.5 | 68.8 | 72.9 | +4.0 | 91.5 | 92.6 | 92.7 | 75.5 | 79.0 | 78.9 | 30.0 | 27.1 | 27.2 |
| ImageNet-100-LT (IR 213) | Test | BaCon slow, 50 epochs | 42.3 | 74.3 | 67.8 | 85.5 | 84.0 | -1.5 | 93.4 | 94.4 | 96.0 | 85.5 | 87.5 | 90.3 | 26.2 | 18.0 | 17.8 |
| ImageNet-100-LT (IR 213) | Test | SimGCD, 50 epochs | 44.6 | 58.2 | 56.4 | 62.9 | 71.4 | +8.4 | 85.2 | 83.4 | 85.9 | 74.0 | 75.4 | 76.7 | 31.8 | 31.6 | 26.4 |
| ImageNet-100-LT (IR 213) | Test | SimGCD slow, 50 epochs | 58.2 | 73.7 | 63.1 | 82.4 | 74.5 | -8.0 | 89.7 | 90.1 | 92.2 | 78.7 | 80.4 | 83.3 | 29.0 | 24.4 | 27.0 |
| ImageNet-100-LT (IR 213) | Test | BaCon, authors' script | 41.6 | 64.1 | 65.1 | 73.5 | 73.9 | +0.5 | 90.3 | 86.6 | 90.2 | 80.2 | 84.9 | 83.6 | 30.2 | 25.2 | 25.8 |
| ImageNet-100-LT (IR 213) | Test | DINOv2 frozen | - | 74.2 | 75.7 | 78.4 | 86.6 | +8.2 | 89.9 | 89.1 | 93.7 | 83.7 | 82.7 | 90.2 | 26.9 | 23.3 | 16.5 |
| CIFAR-100-LT (IR 100) | Test | SelEx | 3.0 | 55.4 | 56.3 | 62.1 | 66.3 | +4.2 | 83.6 | 81.0 | 83.8 | 73.9 | 73.4 | 82.3 | 30.0 | 27.6 | 20.8 |
| CIFAR-100-LT (IR 100) | Test | DINOv2 frozen | - | 67.3 | 67.6 | 72.2 | 77.1 | +4.9 | 68.9 | 73.9 | 79.5 | 75.1 | 72.1 | 81.0 | 26.9 | 21.0 | 19.1 |
| CIFAR-100-LT (IR 50) | Test | BaCon | 46.0 | 59.6 | 62.9 | 65.6 | 70.1 | +4.5 | 82.3 | 81.2 | 83.7 | 77.4 | 77.8 | 83.3 | 26.9 | 24.2 | 18.9 |
| CIFAR-100-LT (IR 50) | Test | BaCon + pt9_w30l | 41.7 | 56.1 | 58.3 | 63.9 | 63.6 | -0.2 | 82.5 | 80.8 | 84.2 | 79.3 | 78.6 | 81.2 | 27.5 | 24.8 | 22.4 |
| CIFAR-100-LT (IR 50) | Test | BaCon + pt11_free | 37.0 | 55.3 | 56.9 | 61.9 | 62.6 | +0.7 | 85.8 | 86.4 | 86.0 | 78.1 | 76.6 | 81.8 | 27.8 | 24.9 | 22.2 |
| CIFAR-100-LT (IR 50) | Test | SelEx | 3.0 | 60.5 | 59.3 | 67.6 | 68.8 | +1.2 | 84.6 | 83.8 | 85.5 | 73.4 | 76.5 | 84.4 | 28.7 | 24.2 | 19.4 |
| CIFAR-100-LT (IR 50) | Test | DINOv2 frozen | - | 67.3 | 72.8 | 72.1 | 76.6 | +3.8 | 68.9 | 74.0 | 80.8 | 75.1 | 72.3 | 81.6 | 26.9 | 21.0 | 18.3 |
| Aircraft (IR 10) | Test | BaCon | 31.7 | 40.5 | 39.7 | 38.8 | 42.2 | +1.7 | 55.5 | 53.0 | 61.5 | 45.6 | 44.2 | 49.4 | 31.4 | 33.1 | 29.6 |
| Aircraft (IR 10) | Test | BaCon + pt9_w30l | 33.2 | 37.4 | 35.9 | 38.9 | 43.6 | +4.7 | 59.4 | 60.1 | 60.4 | 44.2 | 44.4 | 46.9 | 31.7 | 32.3 | 30.0 |
| Aircraft (IR 10) | Test | SimGCD | 40.3 | 40.4 | 38.9 | 40.8 | 42.8 | +2.0 | 58.8 | 59.7 | 61.2 | 44.0 | 44.7 | 47.0 | 28.5 | 29.6 | 27.1 |
| Aircraft (IR 10) | Test | BaCon + pt11_free | 30.8 | 36.8 | 36.1 | 37.5 | 42.4 | +4.9 | 57.9 | 57.8 | 60.0 | 44.7 | 44.0 | 47.4 | 32.9 | 33.5 | 31.0 |
| Cars (IR 10) | Test | BaCon | 25.3 | 47.4 | 45.2 | 49.4 | 55.5 | +6.1 | 62.1 | 61.2 | 69.0 | 56.0 | 58.2 | 64.6 | 29.6 | 30.5 | 27.7 |
| Cars (IR 10) | Test | BaCon + pt9_w30l | 25.7 | 47.2 | 43.9 | 50.2 | 52.9 | +2.7 | 70.9 | 70.7 | 72.7 | 63.2 | 64.8 | 67.9 | 30.5 | 29.3 | 27.9 |
| Cars (IR 10) | Test | SimGCD | 45.8 | 46.5 | 43.2 | 48.0 | 52.7 | +4.7 | 67.9 | 69.5 | 72.6 | 57.0 | 61.1 | 64.8 | 29.4 | 29.0 | 28.3 |
| Cars (IR 10) | Test | BaCon + pt11_free | 24.7 | 50.0 | 47.6 | 52.3 | 55.0 | +2.7 | 71.9 | 71.2 | 75.1 | 64.8 | 66.8 | 69.2 | 31.4 | 31.0 | 28.6 |
| Cars (IR 10) | Test | DINOv2 frozen | - | 25.6 | 23.9 | 25.3 | 31.0 | +5.4 | 29.0 | 31.0 | 36.2 | 26.7 | 26.7 | 34.0 | 21.4 | 22.2 | 24.2 |
| CUB (IR 10) | Test | BaCon | 33.5 | 62.6 | 59.8 | 65.6 | 68.0 | +2.4 | 69.4 | 71.7 | 76.8 | 64.5 | 67.5 | 73.2 | 32.4 | 32.5 | 29.3 |
| CUB (IR 10) | Test | BaCon + pt9_w30l | 33.6 | 63.4 | 58.1 | 66.0 | 66.6 | +0.6 | 75.5 | 75.9 | 78.2 | 68.8 | 70.4 | 74.3 | 31.9 | 31.7 | 30.0 |
| CUB (IR 10) | Test | SimGCD | 39.9 | 59.9 | 54.9 | 61.7 | 64.0 | +2.4 | 73.9 | 74.5 | 76.8 | 66.1 | 66.6 | 73.1 | 31.7 | 32.3 | 29.6 |
| CUB (IR 10) | Test | BaCon + pt11_free | 34.8 | 62.4 | 58.6 | 64.1 | 65.0 | +0.9 | 72.1 | 72.8 | 77.9 | 67.2 | 69.2 | 72.7 | 33.7 | 33.2 | 31.5 |

### Published format (table 4 of BaCon, table 3 of LTL): Test, thirds of the Known (k) and of the Novel (u) classes, Std over the three groups
Published for CIFAR-100-LT at imbalance 100, k-means on DINO ViT-B/16, k Many / Med / Few / Std, u Many / Med / Few / Std, All: BaCon-S 74.4 / 67.1 / 60.8 / 5.6, 73.7 / 66.1 / 59.8 / 5.7, 67.2; LTL 80.9 / 73.6 / 69.2 / 4.8, 79.6 / 73.1 / 68.8 / 4.5, 74.4.

| set | features of | grouping | All | kMany | kMed | kFew | kStd | uMany | uMed | uFew | uStd |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ImageNet-100-LT (IR 213) | BaCon | RAW+KM | 77.5 | 94.4 | 88.9 | 74.2 | 8.6 | 78.3 | 68.6 | 61.9 | 7.4 |
| ImageNet-100-LT (IR 213) | BaCon | SSKM | 73.7 | 93.2 | 88.9 | 75.7 | 7.8 | 74.4 | 58.7 | 52.4 | 9.5 |
| ImageNet-100-LT (IR 213) | BaCon | RAW+CW | 79.9 | 94.0 | 90.0 | 75.8 | 7.9 | 81.2 | 72.2 | 66.8 | 6.9 |
| ImageNet-100-LT (IR 213) | BaCon | MNG | 82.3 | 94.6 | 92.5 | 79.3 | 6.8 | 82.8 | 75.4 | 70.0 | 5.9 |
| ImageNet-100-LT (IR 213) | SimGCD | RAW+KM | 66.2 | 72.9 | 87.4 | 69.8 | 8.1 | 63.5 | 53.1 | 50.5 | 7.6 |
| ImageNet-100-LT (IR 213) | SimGCD | SSKM | 63.8 | 68.8 | 85.8 | 70.5 | 8.0 | 62.9 | 51.3 | 43.7 | 8.7 |
| ImageNet-100-LT (IR 213) | SimGCD | RAW+CW | 63.9 | 67.0 | 86.7 | 58.9 | 11.7 | 65.6 | 57.2 | 48.5 | 10.0 |
| ImageNet-100-LT (IR 213) | SimGCD | MNG | 73.6 | 70.5 | 91.2 | 78.4 | 8.7 | 79.2 | 71.3 | 50.9 | 12.7 |
| ImageNet-100-LT (IR 213) | BaCon, 50 epochs | RAW+KM | 76.9 | 94.5 | 87.9 | 75.3 | 8.0 | 85.0 | 66.0 | 54.4 | 14.2 |
| ImageNet-100-LT (IR 213) | BaCon, 50 epochs | SSKM | 75.0 | 96.0 | 86.8 | 79.3 | 6.8 | 75.9 | 62.2 | 51.3 | 10.6 |
| ImageNet-100-LT (IR 213) | BaCon, 50 epochs | RAW+CW | 80.1 | 96.0 | 87.6 | 76.1 | 8.2 | 84.8 | 74.3 | 63.3 | 8.9 |
| ImageNet-100-LT (IR 213) | BaCon, 50 epochs | MNG | 81.4 | 95.7 | 90.2 | 82.7 | 5.4 | 85.0 | 71.9 | 64.3 | 8.8 |
| ImageNet-100-LT (IR 213) | BaCon slow, 50 epochs | RAW+KM | 84.4 | 95.0 | 88.3 | 78.9 | 6.8 | 90.8 | 83.4 | 71.1 | 8.2 |
| ImageNet-100-LT (IR 213) | BaCon slow, 50 epochs | SSKM | 79.1 | 95.9 | 88.0 | 82.3 | 6.1 | 81.2 | 73.2 | 55.0 | 11.3 |
| ImageNet-100-LT (IR 213) | BaCon slow, 50 epochs | RAW+CW | 89.1 | 95.8 | 88.7 | 87.5 | 3.7 | 93.1 | 85.8 | 84.4 | 4.0 |
| ImageNet-100-LT (IR 213) | BaCon slow, 50 epochs | MNG | 90.1 | 96.9 | 95.0 | 89.1 | 3.3 | 91.0 | 89.5 | 79.6 | 6.0 |
| ImageNet-100-LT (IR 213) | SimGCD, 50 epochs | RAW+KM | 72.5 | 87.6 | 87.0 | 68.4 | 9.0 | 79.2 | 64.0 | 50.0 | 12.0 |
| ImageNet-100-LT (IR 213) | SimGCD, 50 epochs | SSKM | 70.0 | 83.1 | 87.0 | 69.7 | 7.4 | 80.0 | 56.7 | 45.0 | 14.7 |
| ImageNet-100-LT (IR 213) | SimGCD, 50 epochs | RAW+CW | 73.9 | 84.3 | 86.7 | 65.1 | 9.7 | 79.4 | 66.6 | 62.4 | 7.5 |
| ImageNet-100-LT (IR 213) | SimGCD, 50 epochs | MNG | 78.0 | 84.3 | 90.6 | 81.5 | 3.8 | 80.1 | 69.1 | 62.6 | 7.6 |
| ImageNet-100-LT (IR 213) | SimGCD slow, 50 epochs | RAW+KM | 80.7 | 91.2 | 89.8 | 81.1 | 4.6 | 85.0 | 70.6 | 67.3 | 8.0 |
| ImageNet-100-LT (IR 213) | SimGCD slow, 50 epochs | SSKM | 72.7 | 88.7 | 87.1 | 77.1 | 5.2 | 63.2 | 69.2 | 51.1 | 7.9 |
| ImageNet-100-LT (IR 213) | SimGCD slow, 50 epochs | RAW+CW | 84.3 | 92.5 | 89.2 | 84.5 | 3.4 | 77.1 | 81.4 | 81.2 | 2.6 |
| ImageNet-100-LT (IR 213) | SimGCD slow, 50 epochs | MNG | 83.3 | 91.8 | 94.6 | 89.1 | 2.2 | 80.6 | 83.2 | 61.1 | 10.1 |
| ImageNet-100-LT (IR 213) | BaCon, authors' script | RAW+KM | 78.2 | 95.7 | 91.3 | 73.2 | 9.8 | 82.4 | 71.0 | 56.9 | 10.4 |
| ImageNet-100-LT (IR 213) | BaCon, authors' script | SSKM | 78.2 | 94.1 | 92.5 | 78.3 | 7.1 | 81.8 | 70.0 | 53.7 | 11.6 |
| ImageNet-100-LT (IR 213) | BaCon, authors' script | RAW+CW | 81.7 | 95.0 | 92.4 | 80.4 | 6.4 | 74.0 | 80.8 | 68.0 | 6.0 |
| ImageNet-100-LT (IR 213) | BaCon, authors' script | MNG | 82.6 | 95.3 | 92.5 | 82.4 | 5.6 | 83.2 | 76.1 | 66.8 | 7.1 |
| ImageNet-100-LT (IR 213) | DINOv2 frozen | RAW+KM | 82.6 | 90.8 | 80.9 | 72.6 | 7.8 | 93.5 | 82.0 | 76.9 | 7.5 |
| ImageNet-100-LT (IR 213) | DINOv2 frozen | SSKM | 81.3 | 92.7 | 82.4 | 76.7 | 6.8 | 82.2 | 78.8 | 75.6 | 3.9 |
| ImageNet-100-LT (IR 213) | DINOv2 frozen | RAW+CW | 83.4 | 88.6 | 81.5 | 79.6 | 4.0 | 89.1 | 84.1 | 78.1 | 4.6 |
| ImageNet-100-LT (IR 213) | DINOv2 frozen | MNG | 90.2 | 94.8 | 92.7 | 88.4 | 2.7 | 93.5 | 86.7 | 85.3 | 3.6 |
| CIFAR-100-LT (IR 100) | SelEx | RAW+KM | 71.0 | 86.1 | 75.1 | 58.5 | 11.4 | 81.5 | 57.9 | 51.3 | 14.4 |
| CIFAR-100-LT (IR 100) | SelEx | SSKM | 70.3 | 85.8 | 76.2 | 58.3 | 11.4 | 79.9 | 43.2 | 55.2 | 16.4 |
| CIFAR-100-LT (IR 100) | SelEx | RAW+CW | 72.2 | 86.2 | 76.7 | 61.2 | 10.3 | 61.6 | 56.6 | 70.1 | 6.6 |
| CIFAR-100-LT (IR 100) | SelEx | MNG | 77.5 | 87.9 | 81.6 | 68.3 | 8.2 | 66.2 | 82.7 | 63.0 | 9.9 |
| CIFAR-100-LT (IR 100) | DINOv2 frozen | RAW+KM | 70.5 | 69.2 | 73.2 | 67.7 | 2.5 | 74.4 | 70.8 | 72.0 | 4.7 |
| CIFAR-100-LT (IR 100) | DINOv2 frozen | SSKM | 71.1 | 80.6 | 74.7 | 69.5 | 4.6 | 68.3 | 40.3 | 61.5 | 12.0 |
| CIFAR-100-LT (IR 100) | DINOv2 frozen | RAW+CW | 72.7 | 76.1 | 72.4 | 73.8 | 1.7 | 65.3 | 70.5 | 66.0 | 5.4 |
| CIFAR-100-LT (IR 100) | DINOv2 frozen | MNG | 79.2 | 82.3 | 80.3 | 77.9 | 1.8 | 66.9 | 82.4 | 75.5 | 6.6 |
| CIFAR-100-LT (IR 50) | BaCon | RAW+KM | 73.2 | 86.4 | 78.8 | 61.7 | 10.3 | 72.6 | 63.1 | 57.2 | 8.4 |
| CIFAR-100-LT (IR 50) | BaCon | SSKM | 71.6 | 86.9 | 80.7 | 64.2 | 9.6 | 44.0 | 43.0 | 60.6 | 10.6 |
| CIFAR-100-LT (IR 50) | BaCon | RAW+CW | 74.9 | 85.9 | 79.1 | 67.7 | 7.6 | 68.7 | 63.2 | 62.8 | 6.7 |
| CIFAR-100-LT (IR 50) | BaCon | MNG | 79.1 | 87.5 | 84.5 | 72.3 | 6.6 | 72.6 | 75.9 | 61.6 | 8.1 |
| CIFAR-100-LT (IR 50) | BaCon + pt9_w30l | RAW+KM | 72.7 | 89.1 | 81.8 | 57.8 | 13.4 | 61.7 | 67.1 | 49.6 | 7.5 |
| CIFAR-100-LT (IR 50) | BaCon + pt9_w30l | SSKM | 72.8 | 89.2 | 81.9 | 61.3 | 11.9 | 53.9 | 61.0 | 48.7 | 9.2 |
| CIFAR-100-LT (IR 50) | BaCon + pt9_w30l | RAW+CW | 74.4 | 88.9 | 80.8 | 65.2 | 9.9 | 57.9 | 59.2 | 61.6 | 4.2 |
| CIFAR-100-LT (IR 50) | BaCon + pt9_w30l | MNG | 76.4 | 89.1 | 83.6 | 66.5 | 9.7 | 70.8 | 72.2 | 48.6 | 11.4 |
| CIFAR-100-LT (IR 50) | BaCon + pt11_free | RAW+KM | 73.1 | 87.0 | 80.7 | 57.1 | 12.9 | 84.0 | 65.0 | 52.9 | 13.7 |
| CIFAR-100-LT (IR 50) | BaCon + pt11_free | SSKM | 72.9 | 88.9 | 80.8 | 58.8 | 12.7 | 81.1 | 54.1 | 48.7 | 16.1 |
| CIFAR-100-LT (IR 50) | BaCon + pt11_free | RAW+CW | 75.0 | 87.5 | 81.2 | 64.1 | 9.9 | 85.3 | 58.5 | 54.5 | 14.2 |
| CIFAR-100-LT (IR 50) | BaCon + pt11_free | MNG | 76.9 | 87.7 | 82.5 | 65.8 | 9.4 | 81.9 | 77.8 | 52.4 | 14.3 |
| CIFAR-100-LT (IR 50) | SelEx | RAW+KM | 72.9 | 89.1 | 77.9 | 60.9 | 11.6 | 75.6 | 54.7 | 54.9 | 13.0 |
| CIFAR-100-LT (IR 50) | SelEx | SSKM | 70.4 | 88.6 | 80.2 | 60.0 | 12.2 | 63.3 | 26.9 | 54.1 | 17.1 |
| CIFAR-100-LT (IR 50) | SelEx | RAW+CW | 76.0 | 88.2 | 81.1 | 70.0 | 7.5 | 74.6 | 57.6 | 53.0 | 9.5 |
| CIFAR-100-LT (IR 50) | SelEx | MNG | 79.6 | 89.6 | 84.2 | 72.1 | 7.3 | 71.2 | 80.4 | 59.7 | 10.1 |
| CIFAR-100-LT (IR 50) | DINOv2 frozen | RAW+KM | 70.5 | 69.2 | 73.2 | 67.7 | 2.5 | 74.4 | 70.8 | 72.0 | 4.7 |
| CIFAR-100-LT (IR 50) | DINOv2 frozen | SSKM | 72.6 | 80.0 | 73.8 | 74.1 | 3.9 | 50.7 | 57.7 | 69.0 | 11.4 |
| CIFAR-100-LT (IR 50) | DINOv2 frozen | RAW+CW | 72.8 | 76.2 | 70.8 | 74.1 | 2.4 | 65.3 | 73.4 | 68.7 | 4.4 |
| CIFAR-100-LT (IR 50) | DINOv2 frozen | MNG | 79.7 | 82.9 | 82.8 | 76.4 | 3.0 | 71.8 | 83.1 | 71.5 | 6.0 |

---

## 4. Trạng thái Smoke & Đẩy Kaggle Phần C (tối 25/12)

- **`v14 k0`** (`nguyenpham214/v14-pt-k0`, `tam24`, `exit=0`, 13m train): **ĐẠT 5/5 điều kiện** (`in100`: `mng_k=24, mng_m=6, novel_groups=50, largest=1218, known_share=0.3611, pe=0.277@ep1, soft_until=0`; `c100ir100`: `mng_k=19, mng_m=5, novel_groups=20, largest=400, known_share=0.67, LP-FT bb_lr_scale=0.1, pe=0.454@ep1, soft_until=1000000000`; `cub`: `pe=0.000@ep1 -> 1.235@ep2, soft_until=1`).
- **`v12 k0`** (`monkeydluffy314/v12-pt-k0`, `tam07`, `exit=0`, 16m train): **ĐẠT SelEx smoke** (`cars`: `official=True, gfb=9`; `c100`: `official=True, gfb=10`, mở điều kiện đẩy `v14 k21`).
- **Đã đẩy 17/21 kernel thật `v14` lên Kaggle** (`k3, k4, k7–k21`) trên 16 tài khoản GPU đã xác minh (không dùng `tam15`, `tam21`), đồng thời **giữ lại `k1, k2, k5, k6`** chờ xác nhận tài khoản Modal và hạn mức USD cho mục C2.
