# Báo cáo Đánh giá Từng Thành phần của `MNG` (`bao_cao_thanh_phan.md`)

- **Ngày chạy:** 2026-12-26 (giờ Việt Nam)
- **Môi trường & thiết bị:** `D:\gcd-hosts\venv-hosts\Scripts\python.exe` trên **RTX 4050 (`cuda`)**; không sửa `mng_group.py`; không đụng đến bước 15.
- **Lượt chạy tìm thấy (`--list`):** **60/60 lượt** đang có trên đĩa (kiểm cả `--roots` mặc định và có thêm `research_redesign\evidence` đều ra đúng 60 lượt). Toàn bộ 60/60 lượt đều chạy trên **`cuda`** (`v10_air_s3`: 0.5 phút; 59 lượt còn lại chạy `--jobs 2` hết 23 phút đồng hồ, TB 0.59 phút/lượt thường và 1.95 phút/lượt Herbarium).
  - **Các lượt chưa có (đều thuộc đợt bước 15 đang/sắp chạy, đúng ghi chú mục Lệnh chạy):** `SimGCD slow` seed 2 (`IN100`, `C100 IR100`); `Herbarium 19` 200 epoch seed 1 & 2 (`BaCon`, `SimGCD`); `BaCon slow` và `SimGCD slow` trên `Cars`, `Aircraft`, `CUB`, `Herbarium`.
- **Kiểm thử mở đầu trên RTX 4050 (`v10_air_s3_100ep_bacon`):** `[0.5 min, cuda]` ra `D_U`: `k-means 44.3`, `+multi 43.5`, `+known 47.5`, `+tail 47.8` — **khớp chính xác 0.0 điểm** so với mốc kiểm (`44.3 / 43.5 / 47.5 / 47.8`); `[CHECK]` lệch lớn nhất `0.653`.

> [!WARNING]
> **Báo cáo bắt buộc về dòng `[CHECK]`:**
> Dòng cuối khi hoàn tất 60 lượt in:
> `[CHECK] 336 numbers also in scores_cache.csv, largest difference in All: 1.038 (v8f_air_s2_100ep_bacon, D_U, k-means)  LOOK AT THIS`
>
> **Kết quả kiểm tra nguyên nhân (đã kiểm chứng trên CPU):**
> - Trong **336** ô đối chiếu với `report_mng\scores_cache.csv` (chấm trên CPU), **335/336 ô đều `< 1.0`**, độ lệch tuyệt đối trung bình chỉ **`0.0525`** (độ lệch có dấu trung bình `-0.0002`, không có độ chệch hệ thống).
> - Toàn bộ **112 ô `+known` (`MNG-`)** có `max diff = 0.882` (0 ô > 1.0); toàn bộ **112 ô `+tail` (`MNG`)** có `max diff = 0.731` (0 ô > 1.0).
> - **Ô duy nhất vượt `1.0`** là `v8f_air_s2_100ep_bacon | D_U | k-means` (`GPU = 43.969` vs `CPU = 45.007`, lệch `-1.038`).
> - Khi chạy lại đúng lượt `v8f_air_s2_100ep_bacon` với `--device cpu` vào thư mục tạm (`scratch/cpu_check_air_s2`), kết quả ra `[0.2 min, cpu] k-means 45.0` và **`[CHECK] largest difference in All: 0.001`**! Điều này khẳng định **100%** độ lệch `1.038` là do thứ tự làm tròn dấu phẩy động `float32` giữa GPU và CPU trong `run_greedy_kmeans_gpu` trên tập nhỏ Aircraft (`100` lớp, ~1.667 ảnh `D_U`), **không phải lỗi của `ablate_mng.py` hay `mng_group.py`**.

---

## 1. Bốn bảng `Build-up` & `Take one part out` (`D_U` và `Test`), bảng `Verdict`, và hai bảng `What a part changes` (chép nguyên văn)

> Nguồn nguyên văn: `D:\gcd-hosts\Ke_hoach_y_tuong_1_2\v14\report_ablation\report_ablation.md` (dòng 16–300).

## Build-up, All, D_U
| set | features of | runs | k-means | + Multi-Prototype | + Known/Novel | + Tail-Aware (full) | gain Multi | gain Known/Novel | gain Tail |
|---|---|---|---|---|---|---|---|---|---|
| ImageNet-100-LT (IR 213) | BaCon slow | 3 | 67.4 | 74.3 | 79.7 | 82.2 | +6.9 | +5.4 | +2.5 |
| ImageNet-100-LT (IR 213) | SimGCD slow | 2 | 61.0 | 66.8 | 68.9 | 74.0 | +5.9 | +2.0 | +5.2 |
| ImageNet-100-LT (IR 213) | BaCon | 3 | 65.3 | 69.3 | 74.4 | 76.8 | +4.0 | +5.1 | +2.4 |
| ImageNet-100-LT (IR 213) | SimGCD | 3 | 54.3 | 60.9 | 60.6 | 64.1 | +6.6 | -0.3 | +3.5 |
| CIFAR-100-LT (IR 100) | BaCon slow | 3 | 55.4 | 60.9 | 73.4 | 78.7 | +5.4 | +12.5 | +5.4 |
| CIFAR-100-LT (IR 100) | SimGCD slow | 2 | 52.6 | 58.9 | 65.0 | 72.0 | +6.3 | +6.1 | +7.0 |
| CIFAR-100-LT (IR 100) | BaCon | 3 | 54.7 | 57.1 | 64.3 | 69.6 | +2.3 | +7.2 | +5.3 |
| CIFAR-100-LT (IR 100) | SimGCD | 3 | 50.2 | 53.6 | 56.9 | 60.1 | +3.4 | +3.4 | +3.2 |
| CIFAR-100-LT (IR 100) | SelEx | 3 | 49.1 | 57.8 | 64.0 | 68.6 | +8.7 | +6.2 | +4.7 |
| Herbarium 19 (IR 46) | BaCon | 3 | 37.8 | 41.7 | 48.5 | 51.1 | +3.9 | +6.9 | +2.5 |
| Herbarium 19 (IR 46) | SimGCD | 3 | 43.9 | 45.8 | 48.5 | 51.6 | +1.9 | +2.6 | +3.2 |
| Herbarium 19 (IR 46) | BaCon, 200 epochs | 1 | 39.7 | 45.9 | 54.3 | 56.8 | +6.2 | +8.4 | +2.5 |
| Herbarium 19 (IR 46) | SimGCD, 200 epochs | 1 | 47.4 | 49.1 | 51.0 | 52.9 | +1.7 | +2.0 | +1.9 |
| CIFAR-100-LT (IR 50) | BaCon | 3 | 59.0 | 62.7 | 70.8 | 74.0 | +3.8 | +8.1 | +3.1 |
| Cars (IR 10) | BaCon | 5 | 48.2 | 52.6 | 59.5 | 60.5 | +4.4 | +7.0 | +1.0 |
| Cars (IR 10) | SimGCD | 3 | 54.1 | 56.2 | 58.9 | 60.1 | +2.1 | +2.7 | +1.2 |
| Aircraft (IR 10) | BaCon | 5 | 44.2 | 45.0 | 48.6 | 49.5 | +0.8 | +3.6 | +0.9 |
| Aircraft (IR 10) | SimGCD | 3 | 47.1 | 48.7 | 48.3 | 51.5 | +1.5 | -0.3 | +3.2 |
| CUB (IR 10) | BaCon | 5 | 57.9 | 58.8 | 65.1 | 65.6 | +0.8 | +6.3 | +0.6 |
| CUB (IR 10) | SimGCD | 3 | 59.2 | 58.3 | 61.4 | 62.8 | -0.9 | +3.1 | +1.5 |

## Take one part out, All, D_U: full method minus the method without the part
| set | features of | runs | full | Multi-Prototype | Pseudo Known/Novel | Tail-Aware | common neighbours | ratio to the smaller side |
|---|---|---|---|---|---|---|---|---|
| ImageNet-100-LT (IR 213) | BaCon slow | 3 | 82.2 | +2.8 | +7.9 | +2.5 | -0.9 | +3.0 |
| ImageNet-100-LT (IR 213) | SimGCD slow | 2 | 74.0 | +3.1 | +7.2 | +5.2 | +3.0 | +1.9 |
| ImageNet-100-LT (IR 213) | BaCon | 3 | 76.8 | +4.0 | +7.5 | +2.4 | +6.3 | +2.9 |
| ImageNet-100-LT (IR 213) | SimGCD | 3 | 64.1 | +2.2 | +3.2 | +3.5 | +1.1 | +0.2 |
| CIFAR-100-LT (IR 100) | BaCon slow | 3 | 78.7 | +1.2 | +17.9 | +5.4 | -0.1 | +1.5 |
| CIFAR-100-LT (IR 100) | SimGCD slow | 2 | 72.0 | +0.8 | +13.1 | +7.0 | +0.3 | +2.2 |
| CIFAR-100-LT (IR 100) | BaCon | 3 | 69.6 | +1.8 | +12.5 | +5.3 | +1.6 | +4.5 |
| CIFAR-100-LT (IR 100) | SimGCD | 3 | 60.1 | -0.1 | +6.6 | +3.2 | +0.2 | +3.1 |
| CIFAR-100-LT (IR 100) | SelEx | 3 | 68.6 | +0.0 | +10.8 | +4.7 | +0.7 | +2.6 |
| Herbarium 19 (IR 46) | BaCon | 3 | 51.1 | +3.8 | +9.4 | +2.5 | +6.0 | +12.8 |
| Herbarium 19 (IR 46) | SimGCD | 3 | 51.6 | +2.8 | +5.8 | +3.2 | +2.4 | +6.8 |
| Herbarium 19 (IR 46) | BaCon, 200 epochs | 1 | 56.8 | +5.0 | +10.9 | +2.5 | +9.1 | +14.4 |
| Herbarium 19 (IR 46) | SimGCD, 200 epochs | 1 | 52.9 | +2.2 | +3.9 | +1.9 | +1.0 | +1.8 |
| CIFAR-100-LT (IR 50) | BaCon | 3 | 74.0 | +2.1 | +11.2 | +3.1 | +0.8 | +4.2 |
| Cars (IR 10) | BaCon | 5 | 60.5 | +4.7 | +7.9 | +1.0 | +5.2 | +3.0 |
| Cars (IR 10) | SimGCD | 3 | 60.1 | +3.3 | +3.9 | +1.2 | +3.2 | +2.6 |
| Aircraft (IR 10) | BaCon | 5 | 49.5 | +1.6 | +4.5 | +0.9 | +3.0 | +3.0 |
| Aircraft (IR 10) | SimGCD | 3 | 51.5 | +2.1 | +2.8 | +3.2 | +0.8 | +1.4 |
| CUB (IR 10) | BaCon | 5 | 65.6 | +3.4 | +6.8 | +0.6 | +9.4 | +8.5 |
| CUB (IR 10) | SimGCD | 3 | 62.8 | +1.5 | +4.5 | +1.5 | +6.2 | +6.3 |

## Build-up, All, Test
| set | features of | runs | k-means | + Multi-Prototype | + Known/Novel | + Tail-Aware (full) | gain Multi | gain Known/Novel | gain Tail |
|---|---|---|---|---|---|---|---|---|---|
| ImageNet-100-LT (IR 213) | BaCon slow | 3 | 84.4 | 84.5 | 87.6 | 89.4 | +0.1 | +3.1 | +1.8 |
| ImageNet-100-LT (IR 213) | SimGCD slow | 2 | 76.6 | 79.9 | 79.1 | 79.2 | +3.3 | -0.8 | +0.1 |
| ImageNet-100-LT (IR 213) | BaCon | 3 | 77.5 | 79.6 | 82.0 | 82.5 | +2.0 | +2.4 | +0.5 |
| ImageNet-100-LT (IR 213) | SimGCD | 3 | 66.2 | 73.5 | 71.1 | 73.6 | +7.3 | -2.4 | +2.5 |
| CIFAR-100-LT (IR 100) | BaCon slow | 3 | 78.5 | 75.6 | 81.8 | 84.4 | -2.9 | +6.2 | +2.6 |
| CIFAR-100-LT (IR 100) | SimGCD slow | 2 | 73.3 | 75.0 | 78.8 | 80.9 | +1.8 | +3.7 | +2.1 |
| CIFAR-100-LT (IR 100) | BaCon | 3 | 70.2 | 71.6 | 74.4 | 76.1 | +1.5 | +2.7 | +1.8 |
| CIFAR-100-LT (IR 100) | SimGCD | 3 | 67.3 | 69.9 | 69.3 | 72.7 | +2.6 | -0.7 | +3.5 |
| CIFAR-100-LT (IR 100) | SelEx | 3 | 65.7 | 67.8 | 69.2 | 71.1 | +2.2 | +1.3 | +1.9 |
| CIFAR-100-LT (IR 50) | BaCon | 3 | 73.2 | 74.4 | 77.6 | 78.9 | +1.2 | +3.2 | +1.4 |
| Cars (IR 10) | BaCon | 5 | 55.2 | 58.8 | 62.0 | 62.9 | +3.6 | +3.2 | +1.0 |
| Cars (IR 10) | SimGCD | 3 | 59.7 | 63.4 | 63.7 | 65.3 | +3.7 | +0.3 | +1.6 |
| Aircraft (IR 10) | BaCon | 5 | 47.2 | 47.1 | 49.4 | 51.1 | -0.0 | +2.3 | +1.7 |
| Aircraft (IR 10) | SimGCD | 3 | 51.4 | 52.7 | 52.8 | 53.3 | +1.3 | +0.1 | +0.5 |
| CUB (IR 10) | BaCon | 5 | 65.5 | 69.4 | 70.3 | 72.6 | +3.9 | +0.9 | +2.3 |
| CUB (IR 10) | SimGCD | 3 | 66.6 | 70.1 | 69.8 | 71.4 | +3.5 | -0.3 | +1.6 |

## Take one part out, All, Test: full method minus the method without the part
| set | features of | runs | full | Multi-Prototype | Pseudo Known/Novel | Tail-Aware | common neighbours | ratio to the smaller side |
|---|---|---|---|---|---|---|---|---|
| ImageNet-100-LT (IR 213) | BaCon slow | 3 | 89.4 | +1.6 | +4.9 | +1.8 | +7.2 | +7.5 |
| ImageNet-100-LT (IR 213) | SimGCD slow | 2 | 79.2 | -1.2 | -0.6 | +0.1 | +5.3 | +3.4 |
| ImageNet-100-LT (IR 213) | BaCon | 3 | 82.5 | +2.6 | +2.9 | +0.5 | +10.9 | +9.0 |
| ImageNet-100-LT (IR 213) | SimGCD | 3 | 73.6 | +3.8 | +0.1 | +2.5 | +9.0 | +7.9 |
| CIFAR-100-LT (IR 100) | BaCon slow | 3 | 84.4 | +2.2 | +8.8 | +2.6 | +3.3 | +4.7 |
| CIFAR-100-LT (IR 100) | SimGCD slow | 2 | 80.9 | +2.9 | +5.9 | +2.1 | +3.6 | +5.2 |
| CIFAR-100-LT (IR 100) | BaCon | 3 | 76.1 | +3.4 | +4.5 | +1.8 | +5.8 | +8.8 |
| CIFAR-100-LT (IR 100) | SimGCD | 3 | 72.7 | +3.2 | +2.8 | +3.5 | +4.3 | +5.9 |
| CIFAR-100-LT (IR 100) | SelEx | 3 | 71.1 | +1.8 | +3.3 | +1.9 | +3.9 | +7.2 |
| CIFAR-100-LT (IR 50) | BaCon | 3 | 78.9 | +3.3 | +4.6 | +1.4 | +4.3 | +6.0 |
| Cars (IR 10) | BaCon | 5 | 62.9 | +5.6 | +4.1 | +1.0 | +12.0 | +11.7 |
| Cars (IR 10) | SimGCD | 3 | 65.3 | +3.8 | +1.8 | +1.6 | +7.9 | +10.8 |
| Aircraft (IR 10) | BaCon | 5 | 51.1 | +2.4 | +4.0 | +1.7 | +6.3 | +6.8 |
| Aircraft (IR 10) | SimGCD | 3 | 53.3 | +0.7 | +0.6 | +0.5 | +3.6 | +5.5 |
| CUB (IR 10) | BaCon | 5 | 72.6 | +3.8 | +3.2 | +2.3 | +9.6 | +8.4 |
| CUB (IR 10) | SimGCD | 3 | 71.4 | +2.9 | +1.3 | +1.6 | +5.9 | +6.3 |

## Verdict (rules in ablate_mng.py; host of the main table: in100 BaCon slow, c100ir100 BaCon slow, herb BaCon, c100 BaCon, cars BaCon, air BaCon, cub BaCon; in brackets the loss on D_U / Test)
| part | ImageNet-100-LT (IR 213) | CIFAR-100-LT (IR 100) | Herbarium 19 (IR 46) | CIFAR-100-LT (IR 50) | Cars (IR 10) | Aircraft (IR 10) | CUB (IR 10) | may be called necessary |
|---|---|---|---|---|---|---|---|---|
| Multi-Prototype | HELPS (+2.8 / +1.6) | HELPS (+1.2 / +2.2) | HELPS (+3.8) | HELPS (+2.1 / +3.3) | HELPS (+4.7 / +5.6) | HELPS (+1.6 / +2.4) | HELPS (+3.4 / +3.8) | yes |
| Pseudo Known/Novel | HELPS (+7.9 / +4.9) | HELPS (+17.9 / +8.8) | HELPS (+9.4) | HELPS (+11.2 / +4.6) | HELPS (+7.9 / +4.1) | HELPS (+4.5 / +4.0) | HELPS (+6.8 / +3.2) | yes |
| Tail-Aware | HELPS (+2.5 / +1.8) | HELPS (+5.4 / +2.6) | HELPS (+2.5) | HELPS (+3.1 / +1.4) | no clear effect (+1.0 / +1.0) | no clear effect (+0.9 / +1.7) | no clear effect (+0.6 / +2.3) | yes |
| common neighbours | no clear effect (-0.9 / +7.2) | no clear effect (-0.1 / +3.3) | HELPS (+6.0) | no clear effect (+0.8 / +4.3) | HELPS (+5.2 / +12.0) | HELPS (+3.0 / +6.3) | HELPS (+9.4 / +9.6) | NO |
| ratio to the smaller side | HELPS (+3.0 / +7.5) | HELPS (+1.5 / +4.7) | HELPS (+12.8) | HELPS (+4.2 / +6.0) | HELPS (+3.0 / +11.7) | HELPS (+3.0 / +6.8) | HELPS (+8.5 / +8.4) | yes |

## What a part changes, D_U: full method minus the method without the part (N->K, N->N', starved: below 0 is better; Few, uFew: above 0 is better)
| set | features of | part | All | Old | New | Few | uFew | N->K | N->N' | starved | micro All |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ImageNet-100-LT (IR 213) | BaCon slow | Multi-Prototype | +2.8 | +0.3 | +5.2 | +7.7 | +14.7 | -0.5 | -11.9 | -6.9 | +8.1 |
| ImageNet-100-LT (IR 213) | BaCon slow | Pseudo Known/Novel | +7.9 | +17.4 | -1.7 | +21.8 | -3.2 | -6.6 | +4.6 | +1.8 | +3.6 |
| ImageNet-100-LT (IR 213) | BaCon slow | Tail-Aware | +2.5 | +6.7 | -1.7 | +8.6 | -2.5 | -4.3 | +3.1 | +2.2 | +1.3 |
| ImageNet-100-LT (IR 213) | BaCon slow | common neighbours | -0.9 | -1.2 | -0.7 | -5.4 | -6.6 | +1.3 | +0.6 | -1.6 | -1.3 |
| ImageNet-100-LT (IR 213) | BaCon slow | ratio to the smaller side | +3.0 | +0.4 | +5.6 | -2.6 | -5.1 | +1.2 | -0.9 | -8.4 | -0.0 |
| ImageNet-100-LT (IR 213) | SimGCD slow | Multi-Prototype | +3.1 | -0.6 | +6.8 | +4.3 | +14.1 | +4.6 | -11.7 | -7.7 | +5.5 |
| ImageNet-100-LT (IR 213) | SimGCD slow | Pseudo Known/Novel | +7.2 | +13.0 | +1.3 | +17.7 | -0.9 | -14.3 | +3.2 | +3.7 | +8.5 |
| ImageNet-100-LT (IR 213) | SimGCD slow | Tail-Aware | +5.2 | +9.4 | +1.0 | +13.9 | +0.3 | -8.9 | +1.2 | +3.7 | +6.0 |
| ImageNet-100-LT (IR 213) | SimGCD slow | common neighbours | +3.0 | -0.2 | +6.2 | +3.9 | +9.6 | +1.4 | -10.4 | -3.7 | +6.0 |
| ImageNet-100-LT (IR 213) | SimGCD slow | ratio to the smaller side | +1.9 | +1.8 | +2.0 | +1.8 | +0.6 | +1.4 | +1.2 | -2.7 | -1.4 |
| ImageNet-100-LT (IR 213) | BaCon | Multi-Prototype | +4.0 | +1.5 | +6.4 | +11.8 | +18.3 | -0.9 | -13.0 | -7.8 | +9.1 |
| ImageNet-100-LT (IR 213) | BaCon | Pseudo Known/Novel | +7.5 | +14.6 | +0.4 | +19.3 | +0.2 | -13.0 | +4.6 | +0.2 | +7.5 |
| ImageNet-100-LT (IR 213) | BaCon | Tail-Aware | +2.4 | +5.3 | -0.6 | +7.0 | -1.8 | -7.6 | -0.1 | +1.8 | +5.3 |
| ImageNet-100-LT (IR 213) | BaCon | common neighbours | +6.3 | -0.3 | +12.9 | +6.6 | +14.4 | -0.2 | -13.1 | -13.1 | +8.7 |
| ImageNet-100-LT (IR 213) | BaCon | ratio to the smaller side | +2.9 | +1.0 | +4.7 | +1.4 | +1.2 | +1.3 | +6.5 | -5.6 | -4.8 |
| ImageNet-100-LT (IR 213) | SimGCD | Multi-Prototype | +2.2 | +2.1 | +2.3 | +2.9 | +2.9 | +0.5 | -3.8 | +0.4 | +2.4 |
| ImageNet-100-LT (IR 213) | SimGCD | Pseudo Known/Novel | +3.2 | +9.6 | -3.1 | +16.2 | +0.7 | -10.3 | +3.0 | +8.7 | +4.8 |
| ImageNet-100-LT (IR 213) | SimGCD | Tail-Aware | +3.5 | +9.4 | -2.4 | +15.7 | +2.5 | -7.6 | +3.2 | +5.8 | +3.4 |
| ImageNet-100-LT (IR 213) | SimGCD | common neighbours | +1.1 | +0.1 | +2.2 | +0.1 | -0.0 | -1.2 | -3.1 | -0.4 | +2.6 |
| ImageNet-100-LT (IR 213) | SimGCD | ratio to the smaller side | +0.2 | +0.7 | -0.4 | +0.0 | -1.3 | +0.6 | +1.6 | -0.9 | -1.4 |
| CIFAR-100-LT (IR 100) | BaCon slow | Multi-Prototype | +1.2 | +2.2 | -2.6 | +2.8 | -3.1 | +2.9 | +0.1 | -1.7 | -0.9 |
| CIFAR-100-LT (IR 100) | BaCon slow | Pseudo Known/Novel | +17.9 | +20.2 | +8.5 | +34.1 | -6.2 | -21.6 | -1.2 | -2.2 | +16.3 |
| CIFAR-100-LT (IR 100) | BaCon slow | Tail-Aware | +5.4 | +5.3 | +5.6 | +8.8 | -1.8 | -15.5 | +0.1 | +1.7 | +6.4 |
| CIFAR-100-LT (IR 100) | BaCon slow | common neighbours | -0.1 | +0.4 | -2.1 | -1.6 | -3.3 | +4.3 | +1.2 | +2.2 | -1.7 |
| CIFAR-100-LT (IR 100) | BaCon slow | ratio to the smaller side | +1.5 | +1.6 | +0.9 | +1.4 | -3.4 | +0.1 | +1.1 | +0.6 | -0.3 |
| CIFAR-100-LT (IR 100) | SimGCD slow | Multi-Prototype | +0.8 | +1.6 | -2.4 | +0.8 | -5.3 | +0.2 | -0.6 | -0.8 | -0.4 |
| CIFAR-100-LT (IR 100) | SimGCD slow | Pseudo Known/Novel | +13.1 | +14.3 | +8.5 | +22.5 | -4.1 | -23.9 | +0.3 | +1.7 | +14.5 |
| CIFAR-100-LT (IR 100) | SimGCD slow | Tail-Aware | +7.0 | +8.2 | +2.3 | +14.6 | -6.3 | -14.2 | +1.8 | +2.5 | +7.7 |
| CIFAR-100-LT (IR 100) | SimGCD slow | common neighbours | +0.3 | +0.4 | -0.1 | -0.3 | +3.1 | +1.5 | +0.5 | +0.8 | -0.7 |
| CIFAR-100-LT (IR 100) | SimGCD slow | ratio to the smaller side | +2.2 | +2.4 | +1.5 | +4.7 | -0.0 | -1.2 | +0.7 | +2.5 | +0.4 |
| CIFAR-100-LT (IR 100) | BaCon | Multi-Prototype | +1.8 | +2.8 | -2.2 | +1.6 | -8.6 | -0.5 | -1.3 | +0.6 | +1.0 |
| CIFAR-100-LT (IR 100) | BaCon | Pseudo Known/Novel | +12.5 | +13.1 | +10.2 | +21.8 | +2.3 | -25.8 | -0.4 | -1.1 | +14.1 |
| CIFAR-100-LT (IR 100) | BaCon | Tail-Aware | +5.3 | +4.7 | +7.6 | +10.3 | +7.7 | -15.3 | -1.1 | -1.7 | +6.7 |
| CIFAR-100-LT (IR 100) | BaCon | common neighbours | +1.6 | +1.3 | +3.1 | +0.5 | +7.5 | +2.7 | -1.5 | -2.8 | -0.2 |
| CIFAR-100-LT (IR 100) | BaCon | ratio to the smaller side | +4.5 | +3.3 | +9.0 | +5.0 | +2.9 | +1.2 | -4.6 | -0.6 | +1.6 |
| CIFAR-100-LT (IR 100) | SimGCD | Multi-Prototype | -0.1 | -0.2 | +0.3 | -1.7 | -2.0 | -1.6 | +0.6 | -3.3 | +0.0 |
| CIFAR-100-LT (IR 100) | SimGCD | Pseudo Known/Novel | +6.6 | +8.0 | +0.7 | +10.6 | -5.1 | -17.5 | +3.3 | +2.8 | +8.8 |
| CIFAR-100-LT (IR 100) | SimGCD | Tail-Aware | +3.2 | +4.3 | -1.1 | +7.6 | -1.2 | -10.3 | +3.1 | +3.9 | +3.2 |
| CIFAR-100-LT (IR 100) | SimGCD | common neighbours | +0.2 | -0.3 | +2.4 | -0.1 | -0.8 | -2.7 | +0.5 | -2.2 | -0.2 |
| CIFAR-100-LT (IR 100) | SimGCD | ratio to the smaller side | +3.1 | +4.0 | -0.6 | +2.5 | -4.7 | -4.2 | +2.6 | -2.2 | +3.8 |
| CIFAR-100-LT (IR 100) | SelEx | Multi-Prototype | +0.0 | +0.6 | -2.4 | +0.3 | -4.2 | +2.9 | -0.4 | +1.1 | -1.0 |
| CIFAR-100-LT (IR 100) | SelEx | Pseudo Known/Novel | +10.8 | +11.9 | +6.7 | +20.5 | -2.5 | -19.1 | +0.4 | +1.1 | +11.7 |
| CIFAR-100-LT (IR 100) | SelEx | Tail-Aware | +4.7 | +5.5 | +1.4 | +8.6 | -8.0 | -13.2 | +2.2 | +0.0 | +6.5 |
| CIFAR-100-LT (IR 100) | SelEx | common neighbours | +0.7 | +0.2 | +2.7 | +0.6 | +1.0 | +0.5 | -0.6 | -1.1 | +0.0 |
| CIFAR-100-LT (IR 100) | SelEx | ratio to the smaller side | +2.6 | +2.2 | +4.2 | +4.1 | +1.4 | -2.9 | +1.6 | -1.1 | +0.9 |
| Herbarium 19 (IR 46) | BaCon | Multi-Prototype | +3.8 | +6.2 | +1.3 | +4.7 | +4.9 | +4.7 | -7.7 | -6.5 | +3.8 |
| Herbarium 19 (IR 46) | BaCon | Pseudo Known/Novel | +9.4 | +21.1 | -2.3 | +9.5 | -3.0 | -0.0 | +0.3 | +1.1 | +5.6 |
| Herbarium 19 (IR 46) | BaCon | Tail-Aware | +2.5 | +4.4 | +0.6 | +2.2 | +1.3 | -0.7 | +0.0 | -1.2 | +2.0 |
| Herbarium 19 (IR 46) | BaCon | common neighbours | +6.0 | +2.8 | +9.3 | +7.2 | +11.0 | -3.0 | -3.2 | -8.7 | +4.7 |
| Herbarium 19 (IR 46) | BaCon | ratio to the smaller side | +12.8 | +7.2 | +18.3 | +10.6 | +12.8 | -14.8 | -6.2 | -14.6 | +15.9 |
| Herbarium 19 (IR 46) | SimGCD | Multi-Prototype | +2.8 | +5.9 | -0.2 | +2.3 | +0.4 | +4.1 | -6.4 | -5.9 | +3.0 |
| Herbarium 19 (IR 46) | SimGCD | Pseudo Known/Novel | +5.8 | +12.2 | -0.7 | +7.2 | -1.2 | -2.7 | -1.0 | -1.4 | +6.1 |
| Herbarium 19 (IR 46) | SimGCD | Tail-Aware | +3.2 | +6.1 | +0.3 | +3.5 | -0.7 | -3.3 | -0.5 | -0.5 | +3.9 |
| Herbarium 19 (IR 46) | SimGCD | common neighbours | +2.4 | +1.0 | +3.8 | +3.0 | +3.4 | -1.9 | +0.0 | -2.6 | +1.2 |
| Herbarium 19 (IR 46) | SimGCD | ratio to the smaller side | +6.8 | +7.9 | +5.7 | +5.8 | +3.0 | -0.9 | -3.1 | -5.5 | +4.8 |
| Herbarium 19 (IR 46) | BaCon, 200 epochs | Multi-Prototype | +5.0 | +7.7 | +2.3 | +5.2 | +5.1 | +3.2 | -8.6 | -8.3 | +5.9 |
| Herbarium 19 (IR 46) | BaCon, 200 epochs | Pseudo Known/Novel | +10.9 | +23.3 | -1.4 | +10.7 | -3.2 | +0.0 | -0.5 | +1.2 | +6.6 |
| Herbarium 19 (IR 46) | BaCon, 200 epochs | Tail-Aware | +2.5 | +5.3 | -0.2 | +1.9 | -0.7 | +0.0 | -0.2 | +0.4 | +2.1 |
| Herbarium 19 (IR 46) | BaCon, 200 epochs | common neighbours | +9.1 | +3.9 | +14.4 | +7.9 | +12.3 | -6.6 | -5.5 | -12.4 | +9.0 |
| Herbarium 19 (IR 46) | BaCon, 200 epochs | ratio to the smaller side | +14.4 | +7.5 | +21.3 | +11.0 | +13.1 | -20.0 | -5.3 | -14.2 | +18.7 |
| Herbarium 19 (IR 46) | SimGCD, 200 epochs | Multi-Prototype | +2.2 | +4.2 | +0.2 | +2.4 | +0.1 | +1.0 | -3.3 | -5.8 | +2.5 |
| Herbarium 19 (IR 46) | SimGCD, 200 epochs | Pseudo Known/Novel | +3.9 | +6.4 | +1.4 | +3.5 | -0.8 | -6.8 | -2.8 | -4.1 | +9.6 |
| Herbarium 19 (IR 46) | SimGCD, 200 epochs | Tail-Aware | +1.9 | +4.0 | -0.2 | +1.4 | -2.1 | -3.2 | -1.2 | -2.5 | +4.7 |
| Herbarium 19 (IR 46) | SimGCD, 200 epochs | common neighbours | +1.0 | -1.4 | +3.4 | +1.5 | +2.3 | -3.7 | +2.3 | -2.2 | +0.2 |
| Herbarium 19 (IR 46) | SimGCD, 200 epochs | ratio to the smaller side | +1.8 | +0.4 | +3.2 | +2.3 | +3.1 | -2.0 | +1.0 | -5.0 | +1.0 |
| CIFAR-100-LT (IR 50) | BaCon | Multi-Prototype | +2.1 | +2.6 | -0.2 | +1.3 | -3.4 | +0.8 | -0.4 | -0.6 | +0.5 |
| CIFAR-100-LT (IR 50) | BaCon | Pseudo Known/Novel | +11.2 | +13.6 | +1.6 | +22.9 | -18.1 | -21.9 | +4.6 | +5.0 | +10.0 |
| CIFAR-100-LT (IR 50) | BaCon | Tail-Aware | +3.1 | +4.1 | -0.6 | +5.1 | -13.3 | -12.4 | +3.0 | +3.9 | +4.1 |
| CIFAR-100-LT (IR 50) | BaCon | common neighbours | +0.8 | +0.6 | +1.4 | +0.5 | +0.0 | +3.0 | -0.1 | -4.4 | -0.9 |
| CIFAR-100-LT (IR 50) | BaCon | ratio to the smaller side | +4.2 | +3.2 | +8.4 | +5.1 | +1.9 | +0.2 | -2.8 | -7.8 | +1.4 |
| Cars (IR 10) | BaCon | Multi-Prototype | +4.7 | +7.0 | +2.4 | +4.6 | +2.5 | +1.0 | -3.2 | -4.1 | +3.6 |
| Cars (IR 10) | BaCon | Pseudo Known/Novel | +7.9 | +17.6 | -1.7 | +10.0 | -6.6 | -4.2 | +3.4 | +3.5 | +5.1 |
| Cars (IR 10) | BaCon | Tail-Aware | +1.0 | +2.6 | -0.7 | +0.6 | -1.3 | -1.4 | +1.6 | +1.7 | +0.6 |
| Cars (IR 10) | BaCon | common neighbours | +5.2 | +4.5 | +6.0 | +3.1 | +3.3 | +1.6 | -7.4 | -5.0 | +5.2 |
| Cars (IR 10) | BaCon | ratio to the smaller side | +3.0 | +3.0 | +3.0 | +3.0 | +2.3 | -1.4 | -1.3 | -1.8 | +2.5 |
| Cars (IR 10) | SimGCD | Multi-Prototype | +3.3 | +4.7 | +1.9 | +4.8 | +3.9 | +1.5 | -2.4 | -4.8 | +1.8 |
| Cars (IR 10) | SimGCD | Pseudo Known/Novel | +3.9 | +7.9 | -0.1 | +5.2 | -5.7 | -7.8 | +4.6 | +2.8 | +3.5 |
| Cars (IR 10) | SimGCD | Tail-Aware | +1.2 | +3.1 | -0.7 | +1.5 | -0.7 | -2.1 | +2.0 | +0.6 | +1.0 |
| Cars (IR 10) | SimGCD | common neighbours | +3.2 | +1.7 | +4.8 | +1.1 | +3.3 | +0.7 | -4.4 | -5.6 | +3.2 |
| Cars (IR 10) | SimGCD | ratio to the smaller side | +2.6 | +3.0 | +2.3 | +3.9 | +3.5 | -1.0 | -1.1 | -1.4 | +2.5 |
| Aircraft (IR 10) | BaCon | Multi-Prototype | +1.6 | +3.2 | +0.1 | +3.3 | -0.0 | +1.9 | -1.8 | -2.5 | +0.7 |
| Aircraft (IR 10) | BaCon | Pseudo Known/Novel | +4.5 | +10.5 | -1.5 | +8.6 | -6.0 | -2.7 | +2.4 | +2.3 | +2.7 |
| Aircraft (IR 10) | BaCon | Tail-Aware | +0.9 | +3.2 | -1.4 | +0.5 | -4.7 | -1.9 | +2.2 | +2.9 | +1.1 |
| Aircraft (IR 10) | BaCon | common neighbours | +3.0 | -0.4 | +6.5 | +1.5 | +2.3 | +0.4 | -4.4 | -7.2 | +2.5 |
| Aircraft (IR 10) | BaCon | ratio to the smaller side | +3.0 | +1.3 | +4.7 | +4.2 | +3.0 | +1.0 | -3.5 | -4.8 | +1.9 |
| Aircraft (IR 10) | SimGCD | Multi-Prototype | +2.1 | +2.9 | +1.4 | +6.2 | +4.4 | +2.7 | -3.1 | -2.7 | +0.5 |
| Aircraft (IR 10) | SimGCD | Pseudo Known/Novel | +2.8 | +5.8 | -0.1 | +9.3 | -3.9 | -5.2 | +2.2 | +2.0 | +2.3 |
| Aircraft (IR 10) | SimGCD | Tail-Aware | +3.2 | +7.2 | -0.8 | +8.3 | -2.4 | -3.4 | +2.1 | +1.8 | +2.3 |
| Aircraft (IR 10) | SimGCD | common neighbours | +0.8 | +0.8 | +0.9 | +2.3 | +2.2 | +1.9 | -1.0 | -0.7 | -0.5 |
| Aircraft (IR 10) | SimGCD | ratio to the smaller side | +1.4 | +2.2 | +0.6 | +4.5 | +4.0 | +0.8 | +0.7 | +1.8 | -0.6 |
| CUB (IR 10) | BaCon | Multi-Prototype | +3.4 | +6.6 | +0.2 | +3.9 | -0.6 | +0.9 | -0.9 | -3.3 | +2.0 |
| CUB (IR 10) | BaCon | Pseudo Known/Novel | +6.8 | +13.9 | -0.2 | +10.9 | -6.8 | -3.0 | -0.7 | +1.4 | +5.8 |
| CUB (IR 10) | BaCon | Tail-Aware | +0.6 | +1.4 | -0.3 | +1.2 | -0.8 | -0.1 | +0.2 | -0.1 | +0.3 |
| CUB (IR 10) | BaCon | common neighbours | +9.4 | +7.8 | +11.1 | +10.0 | +12.4 | -3.6 | -5.9 | -12.1 | +9.0 |
| CUB (IR 10) | BaCon | ratio to the smaller side | +8.5 | +7.9 | +9.1 | +9.1 | +10.1 | -2.9 | -5.3 | -10.9 | +8.3 |
| CUB (IR 10) | SimGCD | Multi-Prototype | +1.5 | +3.9 | -1.0 | +5.7 | -0.9 | +0.6 | +1.0 | +1.6 | -1.3 |
| CUB (IR 10) | SimGCD | Pseudo Known/Novel | +4.5 | +7.4 | +1.6 | +7.3 | -6.0 | -7.6 | +1.9 | +3.1 | +4.3 |
| CUB (IR 10) | SimGCD | Tail-Aware | +1.5 | +3.8 | -0.9 | +2.3 | -2.2 | +0.1 | +0.0 | +0.8 | +0.8 |
| CUB (IR 10) | SimGCD | common neighbours | +6.2 | +5.7 | +6.6 | +6.6 | +3.1 | -0.0 | -5.3 | -6.7 | +4.8 |
| CUB (IR 10) | SimGCD | ratio to the smaller side | +6.3 | +6.7 | +5.9 | +7.1 | +3.5 | -1.1 | -4.2 | -6.0 | +5.2 |

## What a part changes, Test: full method minus the method without the part (N->K, N->N', starved: below 0 is better; Few, uFew: above 0 is better)
| set | features of | part | All | Old | New | Few | uFew | N->K | N->N' | starved | micro All |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ImageNet-100-LT (IR 213) | BaCon slow | Multi-Prototype | +1.6 | +2.2 | +1.0 | +0.2 | -1.1 | +0.3 | -1.2 | +0.2 | +1.6 |
| ImageNet-100-LT (IR 213) | BaCon slow | Pseudo Known/Novel | +4.9 | +8.2 | +1.7 | +6.9 | +2.0 | -1.3 | -0.3 | -4.2 | +4.9 |
| ImageNet-100-LT (IR 213) | BaCon slow | Tail-Aware | +1.8 | +4.3 | -0.7 | +2.9 | -1.8 | -0.2 | +0.8 | +0.7 | +1.8 |
| ImageNet-100-LT (IR 213) | BaCon slow | common neighbours | +7.2 | +1.9 | +12.5 | +7.6 | +11.7 | -1.5 | -11.1 | -11.3 | +7.2 |
| ImageNet-100-LT (IR 213) | BaCon slow | ratio to the smaller side | +7.5 | +1.8 | +13.2 | +11.0 | +18.6 | -4.3 | -8.8 | -13.3 | +7.5 |
| ImageNet-100-LT (IR 213) | SimGCD slow | Multi-Prototype | -1.2 | +2.0 | -4.3 | -2.3 | -7.7 | +4.2 | +0.1 | +4.0 | -1.2 |
| ImageNet-100-LT (IR 213) | SimGCD slow | Pseudo Known/Novel | -0.6 | +3.2 | -4.4 | +1.8 | -7.4 | -1.0 | +5.4 | +3.0 | -0.6 |
| ImageNet-100-LT (IR 213) | SimGCD slow | Tail-Aware | +0.1 | +3.1 | -2.8 | -1.1 | -6.8 | -0.8 | +3.6 | +0.3 | +0.1 |
| ImageNet-100-LT (IR 213) | SimGCD slow | common neighbours | +5.3 | -0.0 | +10.6 | +6.6 | +13.2 | -4.2 | -6.3 | -9.3 | +5.3 |
| ImageNet-100-LT (IR 213) | SimGCD slow | ratio to the smaller side | +3.4 | +0.7 | +6.2 | +2.7 | +5.6 | -1.6 | -4.7 | -7.0 | +3.4 |
| ImageNet-100-LT (IR 213) | BaCon | Multi-Prototype | +2.6 | +2.1 | +3.1 | +1.4 | +1.3 | -0.1 | -3.0 | -0.7 | +2.6 |
| ImageNet-100-LT (IR 213) | BaCon | Pseudo Known/Novel | +2.9 | +3.9 | +2.0 | +4.2 | +3.1 | -1.3 | -0.7 | -2.9 | +2.9 |
| ImageNet-100-LT (IR 213) | BaCon | Tail-Aware | +0.5 | +1.4 | -0.4 | +1.7 | +0.8 | -0.4 | +0.8 | +0.4 | +0.5 |
| ImageNet-100-LT (IR 213) | BaCon | common neighbours | +10.9 | +0.7 | +21.0 | +12.7 | +24.5 | -1.2 | -19.9 | -18.9 | +10.9 |
| ImageNet-100-LT (IR 213) | BaCon | ratio to the smaller side | +9.0 | +1.1 | +17.0 | +11.1 | +21.6 | -3.7 | -13.3 | -16.4 | +9.0 |
| ImageNet-100-LT (IR 213) | SimGCD | Multi-Prototype | +3.8 | +2.8 | +4.8 | +0.7 | -4.1 | +0.7 | -5.5 | -1.8 | +3.8 |
| ImageNet-100-LT (IR 213) | SimGCD | Pseudo Known/Novel | +0.1 | +0.1 | +0.1 | -0.4 | -4.7 | -1.5 | +1.4 | +0.2 | +0.1 |
| ImageNet-100-LT (IR 213) | SimGCD | Tail-Aware | +2.5 | +2.8 | +2.3 | +0.6 | -1.4 | -3.6 | +1.3 | -2.7 | +2.5 |
| ImageNet-100-LT (IR 213) | SimGCD | common neighbours | +9.0 | +0.9 | +17.1 | +11.0 | +18.7 | -6.6 | -10.4 | -18.7 | +9.0 |
| ImageNet-100-LT (IR 213) | SimGCD | ratio to the smaller side | +7.9 | +1.3 | +14.4 | +9.6 | +14.9 | -7.3 | -7.1 | -12.9 | +7.9 |
| CIFAR-100-LT (IR 100) | BaCon slow | Multi-Prototype | +2.2 | +2.0 | +2.6 | +1.5 | +0.2 | -1.2 | -1.4 | -3.9 | +2.2 |
| CIFAR-100-LT (IR 100) | BaCon slow | Pseudo Known/Novel | +8.8 | +8.7 | +9.0 | +13.1 | +7.6 | -9.8 | +0.7 | -7.8 | +8.8 |
| CIFAR-100-LT (IR 100) | BaCon slow | Tail-Aware | +2.6 | +1.0 | +8.8 | +4.6 | +9.1 | -7.9 | -0.9 | -9.4 | +2.6 |
| CIFAR-100-LT (IR 100) | BaCon slow | common neighbours | +3.3 | +1.5 | +10.6 | +3.6 | +5.0 | -3.1 | -7.5 | -11.1 | +3.3 |
| CIFAR-100-LT (IR 100) | BaCon slow | ratio to the smaller side | +4.7 | +2.1 | +15.2 | +5.9 | +11.2 | -5.7 | -9.5 | -17.2 | +4.7 |
| CIFAR-100-LT (IR 100) | SimGCD slow | Multi-Prototype | +2.9 | +4.0 | -1.3 | +5.4 | +2.0 | +1.7 | -0.4 | +0.0 | +2.9 |
| CIFAR-100-LT (IR 100) | SimGCD slow | Pseudo Known/Novel | +5.9 | +5.9 | +5.6 | +9.0 | +9.4 | -5.3 | -0.3 | -5.8 | +5.9 |
| CIFAR-100-LT (IR 100) | SimGCD slow | Tail-Aware | +2.1 | +1.3 | +5.4 | +3.3 | +5.4 | -4.0 | -1.4 | -6.7 | +2.1 |
| CIFAR-100-LT (IR 100) | SimGCD slow | common neighbours | +3.6 | +2.0 | +10.2 | +7.2 | +21.7 | -3.4 | -6.7 | -11.7 | +3.6 |
| CIFAR-100-LT (IR 100) | SimGCD slow | ratio to the smaller side | +5.2 | +2.8 | +14.7 | +7.3 | +18.3 | -7.5 | -7.2 | -15.0 | +5.2 |
| CIFAR-100-LT (IR 100) | BaCon | Multi-Prototype | +3.4 | +3.1 | +4.8 | +3.6 | -0.9 | -2.6 | -2.2 | -7.2 | +3.4 |
| CIFAR-100-LT (IR 100) | BaCon | Pseudo Known/Novel | +4.5 | +3.2 | +9.6 | +3.6 | +10.3 | -9.3 | -0.3 | -11.1 | +4.5 |
| CIFAR-100-LT (IR 100) | BaCon | Tail-Aware | +1.8 | +0.6 | +6.5 | +0.8 | +1.7 | -5.9 | -0.6 | -7.8 | +1.8 |
| CIFAR-100-LT (IR 100) | BaCon | common neighbours | +5.8 | +2.7 | +18.1 | +5.5 | +8.2 | -9.5 | -8.6 | -22.2 | +5.8 |
| CIFAR-100-LT (IR 100) | BaCon | ratio to the smaller side | +8.8 | +2.5 | +34.2 | +8.5 | +25.0 | -21.3 | -12.9 | -37.2 | +8.8 |
| CIFAR-100-LT (IR 100) | SimGCD | Multi-Prototype | +3.2 | +3.9 | +0.3 | +6.9 | -3.3 | +0.9 | -1.2 | -0.6 | +3.2 |
| CIFAR-100-LT (IR 100) | SimGCD | Pseudo Known/Novel | +2.8 | +2.0 | +6.1 | +3.4 | -0.8 | -8.1 | +2.0 | -6.1 | +2.8 |
| CIFAR-100-LT (IR 100) | SimGCD | Tail-Aware | +3.5 | +2.2 | +8.7 | +1.2 | +0.2 | -9.0 | +0.3 | -12.8 | +3.5 |
| CIFAR-100-LT (IR 100) | SimGCD | common neighbours | +4.3 | +2.0 | +13.4 | +6.5 | +8.4 | -7.4 | -5.9 | -15.6 | +4.3 |
| CIFAR-100-LT (IR 100) | SimGCD | ratio to the smaller side | +5.9 | +1.2 | +24.6 | +6.4 | +21.5 | -18.3 | -6.3 | -22.8 | +5.9 |
| CIFAR-100-LT (IR 100) | SelEx | Multi-Prototype | +1.8 | +2.5 | -1.1 | +4.1 | -0.5 | +1.4 | -0.3 | +0.6 | +1.8 |
| CIFAR-100-LT (IR 100) | SelEx | Pseudo Known/Novel | +3.3 | +3.4 | +2.7 | +5.6 | -5.8 | -2.9 | +0.2 | -3.3 | +3.3 |
| CIFAR-100-LT (IR 100) | SelEx | Tail-Aware | +1.9 | +1.3 | +4.6 | +3.4 | -3.0 | -4.2 | -0.4 | -8.3 | +1.9 |
| CIFAR-100-LT (IR 100) | SelEx | common neighbours | +3.9 | +1.9 | +11.6 | +6.7 | +9.3 | -6.0 | -5.7 | -14.4 | +3.9 |
| CIFAR-100-LT (IR 100) | SelEx | ratio to the smaller side | +7.2 | +3.6 | +21.7 | +11.6 | +14.4 | -14.1 | -7.6 | -20.6 | +7.2 |
| CIFAR-100-LT (IR 50) | BaCon | Multi-Prototype | +3.3 | +3.4 | +2.6 | +5.0 | -0.7 | -2.0 | -0.6 | -5.6 | +3.3 |
| CIFAR-100-LT (IR 50) | BaCon | Pseudo Known/Novel | +4.6 | +4.7 | +4.0 | +4.6 | -3.2 | -6.1 | +2.2 | -5.0 | +4.6 |
| CIFAR-100-LT (IR 50) | BaCon | Tail-Aware | +1.4 | +0.7 | +3.9 | +0.8 | +0.1 | -5.2 | +1.2 | -5.0 | +1.4 |
| CIFAR-100-LT (IR 50) | BaCon | common neighbours | +4.3 | +1.7 | +14.6 | +3.7 | +4.8 | -8.5 | -6.1 | -16.7 | +4.3 |
| CIFAR-100-LT (IR 50) | BaCon | ratio to the smaller side | +6.0 | +1.4 | +24.2 | +5.4 | +16.7 | -13.7 | -10.5 | -30.6 | +6.0 |
| Cars (IR 10) | BaCon | Multi-Prototype | +5.6 | +8.1 | +3.2 | +6.3 | +4.6 | -0.1 | -2.9 | -1.6 | +5.5 |
| Cars (IR 10) | BaCon | Pseudo Known/Novel | +4.1 | +8.4 | -0.1 | +2.7 | -1.0 | -1.6 | +1.7 | -1.0 | +3.9 |
| Cars (IR 10) | BaCon | Tail-Aware | +1.0 | +1.4 | +0.5 | +0.4 | -1.1 | -2.3 | +1.9 | -1.0 | +0.8 |
| Cars (IR 10) | BaCon | common neighbours | +12.0 | +6.0 | +18.0 | +12.2 | +14.1 | -7.5 | -10.1 | -19.0 | +11.9 |
| Cars (IR 10) | BaCon | ratio to the smaller side | +11.7 | +3.9 | +19.5 | +10.8 | +15.1 | -11.3 | -7.8 | -17.8 | +11.5 |
| Cars (IR 10) | SimGCD | Multi-Prototype | +3.8 | +5.6 | +2.0 | +4.4 | +3.3 | +0.8 | -2.8 | -0.6 | +3.8 |
| Cars (IR 10) | SimGCD | Pseudo Known/Novel | +1.8 | +2.7 | +1.0 | +1.3 | -1.2 | -1.9 | +0.9 | -1.5 | +1.7 |
| Cars (IR 10) | SimGCD | Tail-Aware | +1.6 | +2.3 | +0.8 | +1.2 | -1.5 | -1.0 | +0.3 | -1.0 | +1.4 |
| Cars (IR 10) | SimGCD | common neighbours | +7.9 | +4.5 | +11.3 | +12.1 | +15.5 | -3.2 | -7.8 | -8.7 | +7.7 |
| Cars (IR 10) | SimGCD | ratio to the smaller side | +10.8 | +4.2 | +17.4 | +14.8 | +19.1 | -13.6 | -3.5 | -14.9 | +10.6 |
| Aircraft (IR 10) | BaCon | Multi-Prototype | +2.4 | +5.6 | -0.9 | -0.0 | -3.8 | +2.8 | -1.9 | -4.7 | +2.4 |
| Aircraft (IR 10) | BaCon | Pseudo Known/Novel | +4.0 | +6.8 | +1.1 | +3.8 | +0.1 | -4.4 | +3.2 | -3.1 | +4.0 |
| Aircraft (IR 10) | BaCon | Tail-Aware | +1.7 | +2.0 | +1.3 | +2.6 | +0.4 | -4.1 | +2.8 | -2.1 | +1.6 |
| Aircraft (IR 10) | BaCon | common neighbours | +6.3 | +2.4 | +10.1 | +6.2 | +7.2 | -2.2 | -7.8 | -16.7 | +6.2 |
| Aircraft (IR 10) | BaCon | ratio to the smaller side | +6.8 | +2.7 | +10.8 | +8.4 | +10.2 | -3.6 | -7.2 | -15.2 | +6.7 |
| Aircraft (IR 10) | SimGCD | Multi-Prototype | +0.7 | +2.0 | -0.6 | +2.2 | -0.7 | +2.0 | -1.3 | +0.7 | +0.7 |
| Aircraft (IR 10) | SimGCD | Pseudo Known/Novel | +0.6 | +1.9 | -0.7 | +2.2 | +1.2 | -1.4 | +2.1 | +1.8 | +0.6 |
| Aircraft (IR 10) | SimGCD | Tail-Aware | +0.5 | +1.5 | -0.6 | +2.9 | +2.5 | +0.7 | -0.1 | -0.7 | +0.5 |
| Aircraft (IR 10) | SimGCD | common neighbours | +3.6 | -0.1 | +7.2 | +9.9 | +16.4 | -2.1 | -5.0 | -9.3 | +3.5 |
| Aircraft (IR 10) | SimGCD | ratio to the smaller side | +5.5 | +0.7 | +10.3 | +10.2 | +17.4 | -4.9 | -5.3 | -11.6 | +5.5 |
| CUB (IR 10) | BaCon | Multi-Prototype | +3.8 | +5.7 | +1.9 | +2.0 | +0.6 | +1.1 | -2.9 | -1.5 | +3.6 |
| CUB (IR 10) | BaCon | Pseudo Known/Novel | +3.2 | +2.6 | +3.8 | +2.9 | +4.5 | -3.8 | -0.1 | -5.5 | +3.1 |
| CUB (IR 10) | BaCon | Tail-Aware | +2.3 | +0.7 | +3.9 | +2.0 | +4.1 | -4.1 | +0.1 | -5.0 | +2.3 |
| CUB (IR 10) | BaCon | common neighbours | +9.6 | +5.1 | +14.2 | +9.1 | +11.3 | -4.6 | -9.5 | -14.1 | +9.3 |
| CUB (IR 10) | BaCon | ratio to the smaller side | +8.4 | +3.2 | +13.6 | +9.8 | +14.0 | -7.3 | -6.2 | -11.3 | +8.1 |
| CUB (IR 10) | SimGCD | Multi-Prototype | +2.9 | +3.5 | +2.3 | +3.7 | +1.5 | -0.7 | -1.6 | -2.0 | +2.9 |
| CUB (IR 10) | SimGCD | Pseudo Known/Novel | +1.3 | +0.1 | +2.4 | +2.0 | +2.2 | -3.8 | +1.2 | -3.7 | +1.4 |
| CUB (IR 10) | SimGCD | Tail-Aware | +1.6 | +0.7 | +2.4 | +2.4 | +2.0 | -3.1 | +0.6 | -4.8 | +1.6 |
| CUB (IR 10) | SimGCD | common neighbours | +5.9 | +2.9 | +8.9 | +7.9 | +9.3 | -3.1 | -5.9 | -8.8 | +6.0 |
| CUB (IR 10) | SimGCD | ratio to the smaller side | +6.3 | +2.7 | +9.9 | +6.7 | +7.2 | -4.9 | -5.0 | -11.0 | +6.3 |

---

## 2. So sánh với bản thử của Claude (`ablation_26_12\report_ablation_thu.md`, 16 lượt chỉ BaCon)

1. **Bốn tập có cùng số lượt với bản thử của Claude (`ImageNet-100-LT BaCon slow` 3 lượt, `CIFAR-100-LT IR 100 BaCon slow` 3 lượt, `CIFAR-100-LT IR 50 BaCon` 3 lượt, `Herbarium 19 BaCon 200 epochs` 1 lượt):**
   - **KHÔNG có ô nào lệch quá `1.0` điểm** trong cả 4 bảng `Build-up` và `Take one part out` (`D_U` lẫn `Test`). Mọi sai khác chỉ trong khoảng `0.0`–`0.4` điểm (chủ yếu do khác biệt làm tròn k-means GPU vs CPU).

2. **Ba tập fine-grained (`Cars`, `Aircraft`, `CUB` với host `BaCon`) — các ô lệch quá `1.0` điểm:**
   - Nguyên nhân trực tiếp: bản thử của Claude chỉ chạy **2 seed (`runs = 2`)**, trong khi bản đầy đủ chạy **đủ 5 seed (`runs = 5`)**.

| Bảng | Tập (`BaCon`, `2 → 5` lượt) | Cột lệch > 1.0 | Bản thử Claude (`2` lượt) | Bản đầy đủ (`5` lượt) | Chênh lệch |
|---|---|---|---:|---:|---:|
| `Build-up, All, D_U` | Cars (IR 10) | `gain Multi` | `+3.3` | `+4.4` | `+1.1` |
| `Build-up, All, D_U` | CUB (IR 10) | `gain Multi` | `-0.3` | `+0.8` | `+1.1` |
| `Take one part out, All, D_U` | Aircraft (IR 10) | `common neighbours` | `+0.8` | `+3.0` | `+2.2` |
| `Take one part out, All, D_U` | CUB (IR 10) | `Pseudo Known/Novel` | `+8.1` | `+6.8` | `-1.3` |
| `Build-up, All, Test` | Cars (IR 10) | `+ Known/Novel` | `60.6` | `62.0` | `+1.4` |
| `Build-up, All, Test` | Aircraft (IR 10) | `+ Known/Novel` | `50.5` | `49.4` | `-1.1` |
| `Build-up, All, Test` | Aircraft (IR 10) | `gain Tail` | `+0.2` | `+1.7` | `+1.5` |
| `Take one part out, All, Test` | Aircraft (IR 10) | `Tail-Aware` | `+0.2` | `+1.7` | `+1.5` |

3. **Thay đổi đáng chú ý trong bảng `Verdict` so với bản thử:**
   - **`Multi-Prototype` trên `Aircraft`:** đổi từ `no clear effect (+0.6 / +1.5)` → **`HELPS (+1.6 / +2.4)`** (nay `Multi-Prototype` đạt `HELPS` trên **7/7 tập**!).
   - **`Tail-Aware` trên `Cars`:** đổi từ `HELPS (+1.7 / +1.4)` → **`no clear effect (+1.0 / +1.0)`** vì dù cả 5 seed đều dương (s0: `+0.76`, s1: `+0.43`, s2: `+0.30`, s3: `+2.45`, s4: `+0.94`), trung bình 5 seed trên `D_U` là **`+0.98`** (làm tròn hiển thị thành `+1.0` nhưng nằm ngay dưới ngưỡng `>= 1.0` đúng `0.02` điểm).
   - **`common neighbours` trên `Aircraft`:** đổi từ `no clear effect (+0.8 / +5.6)` → **`HELPS (+3.0 / +6.3)`**, nhưng kết luận tổng `may be called necessary` **vẫn giữ nguyên là `NO`** (vì chỉ `HELPS` trên 1/3 tập lệch cao là `Herbarium`, còn `IN100` `-0.9` và `C100 IR100` `-0.1`).
   - **Host dùng trong `Verdict` cho `Herbarium 19`:** đổi từ `BaCon, 200 epochs` (ở bản thử do chỉ có 1 lượt đó) sang **`BaCon` 50 epoch (`3` lượt)** theo thứ tự đầu danh sách `HOSTS["herb"]` trong `ablate_mng.py:46`. Kết luận `HELPS` / `yes` / `NO` cho cả 5 thành phần trên Herbarium **không đổi** (`BaCon 50ep` và `BaCon 200ep` đều cho `HELPS` ở cả 5 thành phần).

---

## 3. Kiểm lại hai nhận xét trên MỌI HOST (đủ 20 cặp `(tập, host)` trên `D_U`)

*Cách đo chuẩn:*
- **Nhận xét 1 ("Multi-Prototype làm giảm `starved` trên `D_U`"):** đọc từ phép bỏ từng phần (`+tail` trừ `-multi`, tức cột `starved` trong `What a part changes, D_U`): **Đúng khi `< 0`**. *(Ghi kèm cột tham chiếu theo `Build-up`: `+multi` trừ `k-means`.)*
- **Nhận xét 2 ("Tail-Aware làm giảm `N->K` trên `D_U`, nhưng làm `uFew` trên `D_U` thấp đi"):** đọc từ `+tail` trừ `+known` trên `D_U`: **Vế 2a đúng khi `Δ(N->K) < 0`**, **Vế 2b đúng khi `Δ(uFew) < 0`**, và **cả hai vế cùng đúng khi cả hai cùng `< 0`**.

### Tổng đếm trên 20 cặp `(tập, host)` (`D_U`)
- **Nhận xét 1 (`Multi-Prototype` giảm `starved`):**
  - Theo `Take one part out` (`+tail − -multi`): **`16/20` ĐÚNG, `4/20` SAI**.
    - 4 cặp SAI: `ImageNet-100-LT | SimGCD (+0.44)`, `CIFAR-100-LT IR 100 | BaCon (+0.56)`, `CIFAR-100-LT IR 100 | SelEx (+1.11)`, `CUB | SimGCD (+1.56)`.
  - *(Tham chiếu theo `Build-up` `+multi − k-means`: **`15/20` ĐÚNG, `5/20` SAI**.)*
- **Nhận xét 2 (`Tail-Aware` giảm `N->K`, nhưng làm `uFew` thấp đi):**
  - **Vế 2a (`N->K` giảm `< 0`):** **`18/20` ĐÚNG, `2/20` SAI** (2 cặp sai đều sát 0: `Herbarium | BaCon 200ep` `+0.01`, `CUB | SimGCD` `+0.08`).
  - **Vế 2b (`uFew` giảm `< 0`):** **`16/20` ĐÚNG, `4/20` SAI** (4 cặp mà `uFew` lại tăng: `IN100 | SimGCD slow +0.34`, `IN100 | SimGCD +2.48`, `C100 IR100 | BaCon +7.66`, `Herbarium | BaCon 50ep +1.31`).
  - **Cả 2 vế cùng đúng đồng thời:** **`14/20` ĐÚNG, `6/20` SAI**.

### Bảng kiểm chi tiết từng cặp `(tập, host)` (`D_U`)

| Tập | Host | Lượt | NX1 (`+tail − -multi`, `starved`) | KQ NX1 | Tham chiếu Build-up (`+multi − KM`, `starved`) | NX2a (`+tail − +known`, `N->K`) | KQ 2a | NX2b (`+tail − +known`, `uFew`) | KQ 2b | KQ NX2 (cả 2 vế) |
|---|---|---:|---:|---|---:|---:|---|---:|---|---|
| ImageNet-100-LT (IR 213) | BaCon slow | 3 | -6.89 | Đúng | -9.33 | -4.32 | Đúng | -2.50 | Đúng | Đúng |
| ImageNet-100-LT (IR 213) | SimGCD slow | 2 | -7.67 | Đúng | -8.33 | -8.89 | Đúng | +0.34 | **Sai** | **Sai** |
| ImageNet-100-LT (IR 213) | BaCon | 3 | -7.78 | Đúng | -8.44 | -7.56 | Đúng | -1.85 | Đúng | Đúng |
| ImageNet-100-LT (IR 213) | SimGCD | 3 | +0.44 | **Sai** | -7.11 | -7.60 | Đúng | +2.48 | **Sai** | **Sai** |
| CIFAR-100-LT (IR 100) | BaCon slow | 3 | -1.67 | Đúng | -1.11 | -15.47 | Đúng | -1.78 | Đúng | Đúng |
| CIFAR-100-LT (IR 100) | SimGCD slow | 2 | -0.83 | Đúng | +2.50 | -14.21 | Đúng | -6.30 | Đúng | Đúng |
| CIFAR-100-LT (IR 100) | BaCon | 3 | +0.56 | **Sai** | +1.67 | -15.34 | Đúng | +7.66 | **Sai** | **Sai** |
| CIFAR-100-LT (IR 100) | SimGCD | 3 | -3.33 | Đúng | +1.11 | -10.29 | Đúng | -1.24 | Đúng | Đúng |
| CIFAR-100-LT (IR 100) | SelEx | 3 | +1.11 | **Sai** | +0.00 | -13.23 | Đúng | -7.97 | Đúng | Đúng |
| Herbarium 19 (IR 46) | BaCon | 3 | -6.53 | Đúng | -4.48 | -0.75 | Đúng | +1.31 | **Sai** | **Sai** |
| Herbarium 19 (IR 46) | SimGCD | 3 | -5.91 | Đúng | -2.79 | -3.26 | Đúng | -0.70 | Đúng | Đúng |
| Herbarium 19 (IR 46) | BaCon, 200 epochs | 1 | -8.29 | Đúng | -5.95 | +0.01 | **Sai** | -0.75 | Đúng | **Sai** |
| Herbarium 19 (IR 46) | SimGCD, 200 epochs | 1 | -5.85 | Đúng | -0.20 | -3.16 | Đúng | -2.15 | Đúng | Đúng |
| CIFAR-100-LT (IR 50) | BaCon | 3 | -0.56 | Đúng | -2.78 | -12.40 | Đúng | -13.31 | Đúng | Đúng |
| Cars (IR 10) | BaCon | 5 | -4.08 | Đúng | -5.92 | -1.40 | Đúng | -1.27 | Đúng | Đúng |
| Cars (IR 10) | SimGCD | 3 | -4.76 | Đúng | -4.99 | -2.11 | Đúng | -0.66 | Đúng | Đúng |
| Aircraft (IR 10) | BaCon | 5 | -2.53 | Đúng | -2.13 | -1.93 | Đúng | -4.75 | Đúng | Đúng |
| Aircraft (IR 10) | SimGCD | 3 | -2.67 | Đúng | -1.56 | -3.42 | Đúng | -2.38 | Đúng | Đúng |
| CUB (IR 10) | BaCon | 5 | -3.33 | Đúng | -3.67 | -0.07 | Đúng | -0.83 | Đúng | Đúng |
| CUB (IR 10) | SimGCD | 3 | +1.56 | **Sai** | +1.33 | +0.08 | **Sai** | -2.21 | Đúng | **Sai** |

---

## 4. Ý kiến của agent

### (a) Bảng nào nên vào bài chính, bảng nào vào phụ lục?
- **Vào bài chính (gọn, đủ lực cho giới hạn trang IJCAI):**
  1. **Một bảng `Build-up` rút gọn (7 dòng ứng với 7 tập trên host chính, ghép cạnh nhau 2 khối `D_U` và `Test`)**: cho thấy trực tiếp bước tiến cộng dồn từ `k-means` → `+Multi` → `+Known/Novel (MNG-)` → `+Full (MNG)` (tăng tổng `+5.3` đến `+23.3` điểm trên `D_U` và `+3.9` đến `+7.4` trên `Test`).
  2. **Một bảng `Take one part out` rút gọn (7 dòng host chính, ghép `D_U` và `Test`) + dòng tóm tắt `Verdict` (`yes/NO`)**: đây là bảng quan trọng nhất về mặt khoa học vì cô lập riêng lẻ từng thành phần, chứng minh 4/5 thành phần đạt chuẩn "cần thiết" (`Multi-Prototype`, `Pseudo Known/Novel`, `Tail-Aware / Anchor Cap`, `ratio to the smaller side`), đồng thời trung thực ghi nhận vai trò đặc thù của `common neighbours` (rất mạnh trên `Test` và miền khó/fine-grained như `Herbarium`, `Cars`, `CUB`, trung tính trên `D_U` của `IN100/C100`).
  3. **Tóm tắt bằng 2–3 câu văn (không cần bảng dài trong bài chính)** các số liệu cơ chế từ `What a part changes`: `Multi-Prototype` giảm đói tâm (`starved`) ở 16/20 cặp `(tập, host)`, còn giới hạn sức chứa neo Known cắt mạnh lỗi `N->K` ở 18/20 cặp (tới `-15.5` điểm trên `C100-LT`) nhưng đánh đổi nhẹ `uFew` trên `D_U` (16/20 cặp).
- **Đưa vào phụ lục:** Toàn bộ bản mở rộng **20 dòng `(tập, host)`** (gồm `SimGCD`, `SimGCD slow`, `BaCon` gốc, `SelEx`, `Herbarium 50ep/200ep`), toàn bộ 2 bảng `What a part changes` (`D_U` & `Test`), và 2 bảng `Errors and tail` (`D_U` & `Test`).

### (b) Tên `"Tail-Aware"` có đúng với việc phần này thật sự làm không, hay nên gọi khác?
- **Nói thẳng: KHÔNG — gọi phần giới hạn sức chứa `1.5 × expected + 5` là `"Tail-Aware"` là đặt nhầm chỗ và rất dễ bị reviewer IJCAI phản bác trực diện!**
- **Bằng chứng từ chính bảng ablation này:**
  1. Thành phần thật sự tạo ra cơ chế **bất biến theo kích thước / nhận thức đuôi dài (Tail-Aware / Size-Invariant)** chính là **`ratio to the smaller side`** (`link(a,b) / min(vol[a], vol[b])`) đi cùng **`Multi-Prototype (5C)`**. Khi bỏ `ratio to the smaller side`, `Herbarium` sụp `-12.8` (50ep) / `-14.4` (200ep), `CUB` tụt `-8.5`, `IN100 Test` tụt `-7.5` (riêng `uFew` trên `Test` tụt tới `-18.6` ở IN100, `-10.7` ở C100 IR100, `-16.8` ở Cars, `-15.7` ở CUB!).
  2. Trong khi đó, phần đang mang tên `"Tail-Aware"` (`room = 1.5 × expected + 5`) thực tế làm nhiệm vụ **đóng trần sức chứa của mỏ neo Known**: nó ngăn các lớp Known lớn hút tràn ảnh Novel (`N->K` giảm ở **18/20 cặp**, đặc biệt `-10.3` đến `-15.5` trên `C100-LT`), nhờ đó cứu `Old` và `kFew` (các lớp Known nhỏ) — **nhưng lại làm `uFew` (lớp Novel ở đuôi) GIẢM ở 16/20 cặp trên `D_U`**! Nếu gọi một thành phần làm tụt `uFew` ở 16/20 cặp là `"Tail-Aware"`, reviewer chỉ cần đọc dòng `What a part changes, D_U` là bắt lỗi được ngay.
- **Đề xuất tên chính xác hơn (không đổi thuật toán hay tham số):**
  - Đổi tên thành phần `1.5 × expected + 5` thành **`Anchor Capacity Cap`** (hoặc **`Known-Anchor Capacity Guard`** / **`Known Size Bound`**).
  - Gắn nhãn **"Tail-Aware / Size-Invariant"** đúng vào chỗ của nó: quy tắc ghép **`Size-Normalized Mutual-kNN Ratio`** (`ratio to the smaller side`). Khi đó tên gọi và số liệu thực nghiệm khớp nhau 100%.

### (c) Người phản biện sẽ hỏi gì về bảng này?
1. **"Tại sao `common neighbours` có `Verdict = NO` (âm nhẹ `-0.9` trên `IN100 D_U` và `-0.1` trên `C100 IR100 D_U`) mà vẫn giữ lại trong phương pháp chính?"**
   - *Cách trả lời bằng số liệu có sẵn:* Trên `D_U` lệch mạnh của `IN100`/`C100` với đặc trưng `BaCon slow` đã rất sạch, điểm gộp chỉ cần kết nối mutual-kNN là đủ tốt; nhưng trên **`Test` cân bằng**, bỏ `common neighbours` làm tụt mạnh ở **16/16 cặp `(tập, host)`** (`-3.3` đến `-12.0` điểm!), và trên **`D_U` của các tập nhiều lớp / fine-grained khó** thì nó cứu rất đậm (`Herbarium 200ep +9.1`, `CUB +9.4`, `Cars +5.2`, `Aircraft +3.0`). Vì `MNG` là một công thức thống nhất cho mọi bộ dữ liệu (không đổi công thức theo từng tập), giữ `common neighbours` mang lại lợi ích trung bình cực lớn và chỉ tốn `-0.1` đến `-0.9` ở 2 tập `D_U`.
2. **"Tại sao trong `Build-up`, thêm `+Multi-Prototype` lại làm `Test All` trên `CIFAR-100-LT BaCon slow` giảm `-2.9` (`78.5 → 75.6`), và thêm `+Known/Novel` làm `SimGCD` trên `IN100 Test` giảm `-2.4` (`73.5 → 71.1`)?"**
   - *Cách trả lời:* (i) `+multi` là phiên bản hoàn toàn không nhãn (chưa có mỏ neo `D_L`), nên trên `Test` cân bằng đồ thị láng giềng có thể nối nhầm 2 lớp ngữ nghĩa gần nhau, nhưng khi thêm mỏ neo và giới hạn sức chứa thì bật lên `84.4` (`+5.9` trên `k-means`); (ii) với đặc trưng `SimGCD`, ranh giới Known–Novel mờ hơn nên mỏ neo không giới hạn (`+known` = `MNG-`) hút tràn ảnh Novel — chính vì thế bước tiếp theo (`+tail` / `Anchor Cap`) cứu lại ngay `+2.5` đến `+3.5` trên `SimGCD`.
3. **"Phép thử `+multi` trong `Build-up` thay đổi đồng thời cả 3 thứ (từ `C` lên `5C` tâm + đồ thị mutual-kNN + quy tắc `ratio`) — làm sao tách được đóng góp của riêng `5C`?"**
   - *Cách trả lời:* Đúng vậy — `Build-up` chỉ minh họa tiến trình từ `k-means` đến `MNG`, còn việc tách riêng đóng góp thuần của `5C` vs `C` nằm ở cột **`Multi-Prototype` (`+tail − -multi`)** trong bảng `Take one part out` (nơi vẫn giữ nguyên đồ thị, neo, `room` và `ratio`, chỉ đổi `5C → C` — và đạt `HELPS` trên **7/7 tập**!).
4. **"Thành phần `Anchor Cap` (`1.5 × expected + 5`) giả định biết số ảnh dự kiến của lớp Known (`n_lab` trên `D_U` theo giao thức 50% gán nhãn, `N/C` trên `Test` cân bằng). Nếu không biết giả định này thì sao?"**
   - *Cách trả lời:* Cột **`+ Known/Novel` (`MNG-`)** trong bảng `Build-up` chính là bản bỏ hoàn toàn giả định kích thước lớp, và nó vẫn vượt `k-means` từ `+4.4` đến `+18.0` trên `D_U` và `+2.2` đến `+8.0` trên `Test` (kèm bằng chứng `MNG-ind` ở Bước 14 không gom cụm `Test`).
5. **"Tại sao `Tail-Aware` (`Anchor Cap`) làm giảm `uFew` trên `D_U` ở 16/20 cặp, và trên `IN100 SimGCD slow Test` thì `-multi` lại cao hơn `+tail` (`-1.2`)?"**
   - *Cách trả lời:* Thừa nhận trung thực trong mục Limitations: giới hạn sức chứa neo Known bảo vệ mạnh `Old`, `Few` và giảm `N->K` (18/20 cặp), nhưng khi khóa trần kích thước Known trên `D_U` lệch mạnh, một phần ảnh bị đẩy ra vùng Novel làm xáo trộn cụm của vài lớp Novel rất hiếm (`uFew`).

### (d) Có lỗi hay chỗ nào đáng ngờ trong script `ablate_mng.py` không?
Đã kiểm toàn bộ `D:\gcd-hosts\Ke_hoach_y_tuong_1_2\v14\ablate_mng.py` (313 dòng). **Không có lỗi sai logic nào làm hỏng bảng số liệu**, và `assert np.array_equal` ở dòng `197` đã xác nhận công tắc đầy đủ khớp bit-for-bit với `mng_group.py` trên cả 60 lượt. Tuy nhiên có **4 điểm đáng lưu ý / dễ gây hiểu nhầm**:

1. **Định nghĩa trong code của `-neighbours` (`ablate_mng.py:67–68`) rộng hơn mô tả văn bản (`ablate_mng.py:12`):**
   - Trong `merge(..., rule="centres")`, hàm điểm là `cosine(total[a], total[b])` — **vẫn chỉ duyệt các cặp đã có cạnh trong `near[a]` (tức vẫn giữ bước lọc đồ thị mutual-kNN)**, đồng thời **bỏ cùng lúc cả trọng số Jaccard láng giềng chung LẪN phép chia `min(vol[a], vol[b])` (`ratio`)**. Vì vậy `-neighbours` không đo việc "bỏ hoàn toàn mutual-kNN", mà đo việc *"vẫn dùng đồ thị mutual-kNN làm mặt nạ cạnh, nhưng thay công thức gộp `Jaccard / min(vol)` bằng `cosine tâm`"*. Nếu viết bài không nói rõ điểm này, reviewer sẽ nhầm tưởng `-neighbours` vẫn giữ `ratio` hoặc bỏ luôn đồ thị mutual-kNN.
2. **Thứ tự chọn host chính cho `Verdict` trên `Herbarium` (`ablate_mng.py:46, 232`):**
   - `HOSTS["herb"]` đặt `"BaCon"` (50ep) trước `"BaCon, 200 epochs"`, nên `h = hs[0]` tự động lấy bản 50ep làm đại diện cho Herbarium trong bảng `Verdict`, trong khi bảng chính bài báo nhiều khả năng sẽ nêu bản 200ep (`61.6` img-avg / `56.8` class-avg). Dù kết luận `HELPS` / `yes` / `NO` ở hai bản giống hệt nhau, cần ghi chú rõ trong báo cáo/bài báo là `Verdict` đang đọc trên bản 50ep (3 seed).
3. **Cảnh báo `[CHECK] ... LOOK AT THIS` khi chạy GPU vs `scores_cache.csv` trên CPU (`ablate_mng.py:254–263`):**
   - Ngưỡng `> 1.0` bị kích hoạt đúng 1/336 ô (`v8f_air_s2_100ep_bacon, D_U, k-means`: `1.038`) thuần túy do khác biệt làm tròn `float32` giữa GPU và CPU của `run_greedy_kmeans_gpu` (đã xác minh chạy lại lượt đó trên CPU chỉ lệch `0.001`). Đây không phải lỗi tính toán, nhưng cho thấy k-means trên tập nhỏ (`Aircraft`) nhạy với sai số phần cứng tới ~1 điểm ở một lượt đơn lẻ (trung bình 5 seed chỉ lệch `0.2`: `44.2` vs `44.4`).
4. **`--roots` mặc định (`ablate_mng.py:268`) chỉ quét `Ke_hoach_y_tuong_1_2`:** Không gây thiếu lượt nào trên tập 60 lượt hiện có (đã đối chiếu với bản thêm `research_redesign\evidence`), chỉ lưu ý để đồng nhất nếu về sau có lượt mới nằm ngoài thư mục `Ke_hoach_y_tuong_1_2`.


---

# Vòng 2 — Đánh giá thành phần đầy đủ sau Bước 15 (`86` lượt, 27/12)

## 0. Thiết lập chạy và kiểm tra hợp lệ

- **Nguồn dữ liệu & phạm vi:** Đã chạy lại `score_mng.py` (đủ `188` lượt Bước 15, không thiếu lượt nào) rồi chạy `ablate_mng.py` trên toàn bộ **`86` lượt** đủ điều kiện của Bước 15 (`28` cặp `(tập, host)` trên `D_U`, `22` cặp `(tập, host)` trên `Test`, thêm `+26` lượt mới so với `60` lượt Vòng 1 gồm đủ 3 seed Herbarium 200ep `BaCon`/`SimGCD`, 1 seed Herbarium `slow`, đủ 3 seed `SimGCD slow` cho IN100/C100, và các lượt `BaCon slow`/`SimGCD slow` 3 seed cho Cars/Aircraft/CUB).
- **Thư mục kết quả:** Lưu riêng tại `D:\gcd-hosts\Ke_hoach_y_tuong_1_2\v14\report_ablation2\` (`report_ablation.md`, `ablation_scores.csv`, `ablation_cache.csv`), **giữ nguyên** toàn bộ `report_ablation\` của Vòng 1.
- **Phần cứng & tiến độ:** Chạy trên RTX 4050 (`cuda`), không sửa `mng_group.py` hay `ablate_mng.py` (72 lượt đầu `--jobs 2`, 14 lượt Herbarium cuối tự chuyển `--jobs 1` để tránh tràn 6 GB VRAM; kết quả vẫn dùng chung cache một lần k-means trong cùng một lượt).
- **Kiểm tra chéo (`[CHECK]`):**
  - `assert np.array_equal` khớp tuyệt đối trên cả 86/86 lượt.
  - `[CHECK] 474 numbers also in scores_cache.csv, largest difference in All: 1.038 (v8f_air_s2_100ep_bacon, D_U, k-means)` — đúng ô duy nhất lệch `1.038` do làm tròn float32 GPU vs CPU đã được xác minh ở Vòng 1 và chấp nhận bỏ qua.
- **Nhãn mới đã sửa theo `ablate_mng.py` bản Vòng 2:**
  - `Tail-Aware (ratio to the smaller side)` = phép chia cho bên nhỏ hơn (`-ratio`).
  - `Pseudo Known/Novel (anchors and room)` = mỏ neo Known + giới hạn sức chứa (`-known`).
  - `room of the anchors alone` = riêng giới hạn sức chứa `1.5 × expected + 5` (`-room`, tức `+tail − +known`).
  - `share of common neighbours` = **mới ở Vòng 2 (`-shared`)**: giữ nguyên phép chia `ratio`, chỉ bỏ trọng số láng giềng chung (mỗi liên kết mutual-kNN tính `1`).
  - `links instead of centres` = `-neighbours` (bỏ cả trọng số láng giềng chung lẫn `ratio`, chỉ giữ mặt nạ cạnh mutual-kNN và ghép theo cosine tâm).

---

## 1. Các bảng đầy đủ từ `report_ablation2\report_ablation.md`

### 1.1. Bảng `Verdict`

*(Host của bảng chính: `in100 BaCon slow`, `c100ir100 BaCon slow`, `herb BaCon` [50ep, 3 seed], `c100 BaCon`, `cars BaCon`, `air BaCon`, `cub BaCon`; trong ngoặc là mức tụt `All` trên `D_U / Test` khi bỏ thành phần.)*

| part | ImageNet-100-LT (IR 213) | CIFAR-100-LT (IR 100) | Herbarium 19 (IR 46) | CIFAR-100-LT (IR 50) | Cars (IR 10) | Aircraft (IR 10) | CUB (IR 10) | may be called necessary |
|---|---|---|---|---|---|---|---|---|
| Multi-Prototype | HELPS (+2.8 / +1.6) | HELPS (+1.2 / +2.2) | HELPS (+3.8) | HELPS (+2.1 / +3.3) | HELPS (+4.7 / +5.6) | HELPS (+1.6 / +2.4) | HELPS (+3.4 / +3.8) | yes |
| Tail-Aware (ratio to the smaller side) | HELPS (+3.0 / +7.5) | HELPS (+1.5 / +4.7) | HELPS (+12.8) | HELPS (+4.2 / +6.0) | HELPS (+3.0 / +11.7) | HELPS (+3.0 / +6.8) | HELPS (+8.5 / +8.4) | yes |
| Pseudo Known/Novel (anchors and room) | HELPS (+7.9 / +4.9) | HELPS (+17.9 / +8.8) | HELPS (+9.4) | HELPS (+11.2 / +4.6) | HELPS (+7.9 / +4.1) | HELPS (+4.5 / +4.0) | HELPS (+6.8 / +3.2) | yes |
| room of the anchors alone | HELPS (+2.5 / +1.8) | HELPS (+5.4 / +2.6) | HELPS (+2.5) | HELPS (+3.1 / +1.4) | no clear effect (+1.0 / +1.0) | no clear effect (+0.9 / +1.7) | no clear effect (+0.6 / +2.3) | yes |
| share of common neighbours | no clear effect (-0.3 / +0.0) | no clear effect (-0.0 / +0.4) | HELPS (+1.3) | no clear effect (+0.0 / +0.2) | no clear effect (+0.5 / +0.6) | no clear effect (-0.4 / +0.3) | no clear effect (+0.8 / +0.3) | NO |
| links instead of centres | no clear effect (-0.9 / +7.2) | no clear effect (-0.1 / +3.3) | HELPS (+6.0) | no clear effect (+0.8 / +4.3) | HELPS (+5.2 / +12.0) | HELPS (+3.0 / +6.3) | HELPS (+9.4 / +9.6) | NO |

### 1.2. Bảng `Take one part out, All, D_U` (`full` trừ bản bỏ từng phần)

| set | features of | runs | full | Multi-Prototype | Tail-Aware (ratio to the smaller side) | Pseudo Known/Novel (anchors and room) | room of the anchors alone | share of common neighbours | links instead of centres |
|---|---|---|---|---|---|---|---|---|---|
| ImageNet-100-LT (IR 213) | BaCon slow | 3 | 82.2 | +2.8 | +3.0 | +7.9 | +2.5 | -0.3 | -0.9 |
| ImageNet-100-LT (IR 213) | SimGCD slow | 3 | 74.1 | +3.6 | +1.5 | +7.0 | +5.3 | +0.5 | +3.4 |
| ImageNet-100-LT (IR 213) | BaCon | 3 | 76.8 | +4.0 | +2.9 | +7.5 | +2.4 | +0.0 | +6.3 |
| ImageNet-100-LT (IR 213) | SimGCD | 3 | 64.1 | +2.2 | +0.2 | +3.2 | +3.5 | -0.4 | +1.1 |
| CIFAR-100-LT (IR 100) | BaCon slow | 3 | 78.7 | +1.2 | +1.5 | +17.9 | +5.4 | -0.0 | -0.1 |
| CIFAR-100-LT (IR 100) | SimGCD slow | 3 | 71.4 | +0.8 | +2.4 | +12.7 | +6.9 | +0.4 | +0.4 |
| CIFAR-100-LT (IR 100) | BaCon | 3 | 69.6 | +1.8 | +4.5 | +12.5 | +5.3 | +0.3 | +1.6 |
| CIFAR-100-LT (IR 100) | SimGCD | 3 | 60.1 | -0.1 | +3.1 | +6.6 | +3.2 | +0.1 | +0.2 |
| CIFAR-100-LT (IR 100) | SelEx | 3 | 68.6 | +0.0 | +2.6 | +10.8 | +4.7 | -0.7 | +0.7 |
| Herbarium 19 (IR 46) | BaCon | 3 | 51.1 | +3.8 | +12.8 | +9.4 | +2.5 | +1.3 | +6.0 |
| Herbarium 19 (IR 46) | SimGCD | 3 | 51.6 | +2.8 | +6.8 | +5.8 | +3.2 | +0.1 | +2.4 |
| Herbarium 19 (IR 46) | BaCon, 200 epochs | 3 | 56.4 | +5.2 | +15.0 | +10.6 | +2.7 | +1.5 | +9.2 |
| Herbarium 19 (IR 46) | SimGCD, 200 epochs | 3 | 52.8 | +2.6 | +2.1 | +4.1 | +2.2 | -0.1 | +1.3 |
| Herbarium 19 (IR 46) | BaCon slow | 1 | 54.5 | +4.8 | +13.2 | +9.4 | +2.7 | +1.0 | +8.4 |
| Herbarium 19 (IR 46) | SimGCD slow | 1 | 53.7 | +3.8 | +7.1 | +6.0 | +3.1 | +0.3 | +3.3 |
| CIFAR-100-LT (IR 50) | BaCon | 3 | 74.0 | +2.1 | +4.2 | +11.2 | +3.1 | +0.0 | +0.8 |
| Cars (IR 10) | BaCon | 5 | 60.5 | +4.7 | +3.0 | +7.9 | +1.0 | +0.5 | +5.2 |
| Cars (IR 10) | SimGCD | 3 | 60.1 | +3.3 | +2.6 | +3.9 | +1.2 | -0.6 | +3.2 |
| Cars (IR 10) | BaCon slow | 3 | 58.7 | +6.3 | +3.5 | +10.7 | +2.1 | -0.2 | +4.8 |
| Cars (IR 10) | SimGCD slow | 3 | 62.1 | +4.2 | +3.3 | +5.9 | +2.4 | +0.1 | +3.3 |
| Aircraft (IR 10) | BaCon | 5 | 49.5 | +1.6 | +3.0 | +4.5 | +0.9 | -0.4 | +3.0 |
| Aircraft (IR 10) | SimGCD | 3 | 51.5 | +2.1 | +1.4 | +2.8 | +3.2 | -0.2 | +0.8 |
| Aircraft (IR 10) | BaCon slow | 3 | 44.0 | +2.7 | +3.3 | +3.9 | +1.3 | +0.0 | +4.4 |
| Aircraft (IR 10) | SimGCD slow | 3 | 49.1 | +0.3 | +1.9 | +1.8 | +1.5 | +0.1 | -0.2 |
| CUB (IR 10) | BaCon | 5 | 65.6 | +3.4 | +8.5 | +6.8 | +0.6 | +0.8 | +9.4 |
| CUB (IR 10) | SimGCD | 3 | 62.8 | +1.5 | +6.3 | +4.5 | +1.5 | +0.1 | +6.2 |
| CUB (IR 10) | BaCon slow | 3 | 71.6 | +3.4 | +9.7 | +12.2 | +2.5 | +0.5 | +10.9 |
| CUB (IR 10) | SimGCD slow | 3 | 70.5 | +2.1 | +7.8 | +13.8 | +1.5 | +0.2 | +7.0 |

### 1.3. Bảng `Take one part out, All, Test` (`full` trừ bản bỏ từng phần)

| set | features of | runs | full | Multi-Prototype | Tail-Aware (ratio to the smaller side) | Pseudo Known/Novel (anchors and room) | room of the anchors alone | share of common neighbours | links instead of centres |
|---|---|---|---|---|---|---|---|---|---|
| ImageNet-100-LT (IR 213) | BaCon slow | 3 | 89.4 | +1.6 | +7.5 | +4.9 | +1.8 | +0.0 | +7.2 |
| ImageNet-100-LT (IR 213) | SimGCD slow | 3 | 79.6 | -0.8 | +3.9 | -0.8 | +0.4 | -0.4 | +5.7 |
| ImageNet-100-LT (IR 213) | BaCon | 3 | 82.5 | +2.6 | +9.0 | +2.9 | +0.5 | +0.1 | +10.9 |
| ImageNet-100-LT (IR 213) | SimGCD | 3 | 73.6 | +3.8 | +7.9 | +0.1 | +2.5 | -0.0 | +9.0 |
| CIFAR-100-LT (IR 100) | BaCon slow | 3 | 84.4 | +2.2 | +4.7 | +8.8 | +2.6 | +0.4 | +3.3 |
| CIFAR-100-LT (IR 100) | SimGCD slow | 3 | 80.9 | +2.9 | +5.6 | +6.0 | +2.4 | +0.3 | +3.7 |
| CIFAR-100-LT (IR 100) | BaCon | 3 | 76.1 | +3.4 | +8.8 | +4.5 | +1.8 | +0.4 | +5.8 |
| CIFAR-100-LT (IR 100) | SimGCD | 3 | 72.7 | +3.2 | +5.9 | +2.8 | +3.5 | +1.0 | +4.3 |
| CIFAR-100-LT (IR 100) | SelEx | 3 | 71.1 | +1.8 | +7.2 | +3.3 | +1.9 | +0.2 | +3.9 |
| CIFAR-100-LT (IR 50) | BaCon | 3 | 78.9 | +3.3 | +6.0 | +4.6 | +1.4 | +0.2 | +4.3 |
| Cars (IR 10) | BaCon | 5 | 62.9 | +5.6 | +11.7 | +4.1 | +1.0 | +0.6 | +12.0 |
| Cars (IR 10) | SimGCD | 3 | 65.3 | +3.8 | +10.8 | +1.8 | +1.6 | +0.8 | +7.9 |
| Cars (IR 10) | BaCon slow | 3 | 61.8 | +6.2 | +9.0 | +3.8 | +1.2 | +0.4 | +13.4 |
| Cars (IR 10) | SimGCD slow | 3 | 67.6 | +4.5 | +9.2 | +2.4 | +1.9 | +1.1 | +8.9 |
| Aircraft (IR 10) | BaCon | 5 | 51.1 | +2.4 | +6.8 | +4.0 | +1.7 | +0.3 | +6.3 |
| Aircraft (IR 10) | SimGCD | 3 | 53.3 | +0.7 | +5.5 | +0.6 | +0.5 | -0.2 | +3.6 |
| Aircraft (IR 10) | BaCon slow | 3 | 45.8 | +3.2 | +5.2 | +4.7 | +2.3 | +0.4 | +6.5 |
| Aircraft (IR 10) | SimGCD slow | 3 | 54.0 | +1.5 | +4.0 | +2.1 | +0.9 | +0.1 | +3.5 |
| CUB (IR 10) | BaCon | 5 | 72.6 | +3.8 | +8.4 | +3.2 | +2.3 | +0.3 | +9.6 |
| CUB (IR 10) | SimGCD | 3 | 71.4 | +2.9 | +6.3 | +1.3 | +1.6 | +0.2 | +5.9 |
| CUB (IR 10) | BaCon slow | 3 | 77.7 | +3.2 | +6.3 | +4.0 | +2.1 | +0.1 | +6.9 |
| CUB (IR 10) | SimGCD slow | 3 | 77.6 | +2.8 | +4.9 | +3.0 | +2.5 | -0.0 | +4.5 |

### 1.4. Bảng `What a part changes, D_U` (`full` trừ bản bỏ từng phần)

*(Quy ước: `N->K`, `N->N'`, `starved` < 0 là tốt hơn; `Few`, `uFew` > 0 là tốt hơn.)*

| set | features of | part | All | Old | New | Few | uFew | N->K | N->N' | starved | micro All |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ImageNet-100-LT (IR 213) | BaCon slow | Multi-Prototype | +2.8 | +0.3 | +5.2 | +7.7 | +14.7 | -0.5 | -11.9 | -6.9 | +8.1 |
| ImageNet-100-LT (IR 213) | BaCon slow | Tail-Aware (ratio to the smaller side) | +3.0 | +0.4 | +5.6 | -2.6 | -5.1 | +1.2 | -0.9 | -8.4 | -0.0 |
| ImageNet-100-LT (IR 213) | BaCon slow | Pseudo Known/Novel (anchors and room) | +7.9 | +17.4 | -1.7 | +21.8 | -3.2 | -6.6 | +4.6 | +1.8 | +3.6 |
| ImageNet-100-LT (IR 213) | BaCon slow | room of the anchors alone | +2.5 | +6.7 | -1.7 | +8.6 | -2.5 | -4.3 | +3.1 | +2.2 | +1.3 |
| ImageNet-100-LT (IR 213) | BaCon slow | share of common neighbours | -0.3 | +0.3 | -0.9 | -1.0 | -2.7 | -0.7 | +1.0 | +1.1 | -0.1 |
| ImageNet-100-LT (IR 213) | BaCon slow | links instead of centres | -0.9 | -1.2 | -0.7 | -5.4 | -6.6 | +1.3 | +0.6 | -1.6 | -1.3 |
| ImageNet-100-LT (IR 213) | SimGCD slow | Multi-Prototype | +3.6 | +0.8 | +6.5 | +5.1 | +11.6 | +3.8 | -12.7 | -7.3 | +6.6 |
| ImageNet-100-LT (IR 213) | SimGCD slow | Tail-Aware (ratio to the smaller side) | +1.5 | +1.8 | +1.2 | +1.7 | +0.1 | +1.6 | +0.7 | -2.7 | -1.1 |
| ImageNet-100-LT (IR 213) | SimGCD slow | Pseudo Known/Novel (anchors and room) | +7.0 | +14.0 | +0.1 | +17.9 | -4.4 | -13.8 | +1.6 | +4.2 | +9.1 |
| ImageNet-100-LT (IR 213) | SimGCD slow | room of the anchors alone | +5.3 | +10.5 | +0.1 | +14.3 | -2.2 | -10.4 | +1.3 | +3.8 | +7.0 |
| ImageNet-100-LT (IR 213) | SimGCD slow | share of common neighbours | +0.5 | +0.3 | +0.7 | +1.6 | +1.5 | -0.4 | -1.2 | -0.4 | +0.9 |
| ImageNet-100-LT (IR 213) | SimGCD slow | links instead of centres | +3.4 | +1.1 | +5.6 | +5.0 | +8.5 | +1.4 | -10.9 | -3.8 | +6.8 |
| ImageNet-100-LT (IR 213) | BaCon | Multi-Prototype | +4.0 | +1.5 | +6.4 | +11.8 | +18.3 | -0.9 | -13.0 | -7.8 | +9.1 |
| ImageNet-100-LT (IR 213) | BaCon | Tail-Aware (ratio to the smaller side) | +2.9 | +1.0 | +4.7 | +1.4 | +1.2 | +1.3 | +6.5 | -5.6 | -4.8 |
| ImageNet-100-LT (IR 213) | BaCon | Pseudo Known/Novel (anchors and room) | +7.5 | +14.6 | +0.4 | +19.3 | +0.2 | -13.0 | +4.6 | +0.2 | +7.5 |
| ImageNet-100-LT (IR 213) | BaCon | room of the anchors alone | +2.4 | +5.3 | -0.6 | +7.0 | -1.8 | -7.6 | -0.1 | +1.8 | +5.3 |
| ImageNet-100-LT (IR 213) | BaCon | share of common neighbours | +0.0 | +0.2 | -0.2 | -0.6 | -1.8 | -0.0 | -0.2 | -0.2 | +0.2 |
| ImageNet-100-LT (IR 213) | BaCon | links instead of centres | +6.3 | -0.3 | +12.9 | +6.6 | +14.4 | -0.2 | -13.1 | -13.1 | +8.7 |
| ImageNet-100-LT (IR 213) | SimGCD | Multi-Prototype | +2.2 | +2.1 | +2.3 | +2.9 | +2.9 | +0.5 | -3.8 | +0.4 | +2.4 |
| ImageNet-100-LT (IR 213) | SimGCD | Tail-Aware (ratio to the smaller side) | +0.2 | +0.7 | -0.4 | +0.0 | -1.3 | +0.6 | +1.6 | -0.9 | -1.4 |
| ImageNet-100-LT (IR 213) | SimGCD | Pseudo Known/Novel (anchors and room) | +3.2 | +9.6 | -3.1 | +16.2 | +0.7 | -10.3 | +3.0 | +8.7 | +4.8 |
| ImageNet-100-LT (IR 213) | SimGCD | room of the anchors alone | +3.5 | +9.4 | -2.4 | +15.7 | +2.5 | -7.6 | +3.2 | +5.8 | +3.4 |
| ImageNet-100-LT (IR 213) | SimGCD | share of common neighbours | -0.4 | -0.3 | -0.5 | -0.4 | -0.6 | -0.2 | +0.8 | +0.7 | -0.6 |
| ImageNet-100-LT (IR 213) | SimGCD | links instead of centres | +1.1 | +0.1 | +2.2 | +0.1 | -0.0 | -1.2 | -3.1 | -0.4 | +2.6 |
| CIFAR-100-LT (IR 100) | BaCon slow | Multi-Prototype | +1.2 | +2.2 | -2.6 | +2.8 | -3.1 | +2.9 | +0.1 | -1.7 | -0.9 |
| CIFAR-100-LT (IR 100) | BaCon slow | Tail-Aware (ratio to the smaller side) | +1.5 | +1.6 | +0.9 | +1.4 | -3.4 | +0.1 | +1.1 | +0.6 | -0.3 |
| CIFAR-100-LT (IR 100) | BaCon slow | Pseudo Known/Novel (anchors and room) | +17.9 | +20.2 | +8.5 | +34.1 | -6.2 | -21.6 | -1.2 | -2.2 | +16.3 |
| CIFAR-100-LT (IR 100) | BaCon slow | room of the anchors alone | +5.4 | +5.3 | +5.6 | +8.8 | -1.8 | -15.5 | +0.1 | +1.7 | +6.4 |
| CIFAR-100-LT (IR 100) | BaCon slow | share of common neighbours | -0.0 | +0.1 | -0.7 | +0.2 | +0.1 | +0.9 | +1.1 | +0.6 | -0.7 |
| CIFAR-100-LT (IR 100) | BaCon slow | links instead of centres | -0.1 | +0.4 | -2.1 | -1.6 | -3.3 | +4.3 | +1.2 | +2.2 | -1.7 |
| CIFAR-100-LT (IR 100) | SimGCD slow | Multi-Prototype | +0.8 | +1.4 | -1.8 | +1.2 | -5.1 | +0.1 | -0.9 | -0.6 | -0.2 |
| CIFAR-100-LT (IR 100) | SimGCD slow | Tail-Aware (ratio to the smaller side) | +2.4 | +2.5 | +1.9 | +4.9 | +2.5 | -2.0 | +1.8 | +1.7 | +0.2 |
| CIFAR-100-LT (IR 100) | SimGCD slow | Pseudo Known/Novel (anchors and room) | +12.7 | +14.2 | +6.7 | +21.6 | -8.2 | -23.5 | +1.6 | +3.3 | +14.1 |
| CIFAR-100-LT (IR 100) | SimGCD slow | room of the anchors alone | +6.9 | +7.9 | +2.8 | +13.7 | -5.1 | -13.9 | +2.1 | +2.2 | +7.6 |
| CIFAR-100-LT (IR 100) | SimGCD slow | share of common neighbours | +0.4 | +0.4 | +0.6 | +0.2 | +0.6 | +0.0 | +0.2 | +0.0 | +0.1 |
| CIFAR-100-LT (IR 100) | SimGCD slow | links instead of centres | +0.4 | +0.5 | -0.3 | -0.3 | +0.3 | +0.8 | +1.4 | +1.7 | -0.5 |
| CIFAR-100-LT (IR 100) | BaCon | Multi-Prototype | +1.8 | +2.8 | -2.2 | +1.6 | -8.6 | -0.5 | -1.3 | +0.6 | +1.0 |
| CIFAR-100-LT (IR 100) | BaCon | Tail-Aware (ratio to the smaller side) | +4.5 | +3.3 | +9.0 | +5.0 | +2.9 | +1.2 | -4.6 | -0.6 | +1.6 |
| CIFAR-100-LT (IR 100) | BaCon | Pseudo Known/Novel (anchors and room) | +12.5 | +13.1 | +10.2 | +21.8 | +2.3 | -25.8 | -0.4 | -1.1 | +14.1 |
| CIFAR-100-LT (IR 100) | BaCon | room of the anchors alone | +5.3 | +4.7 | +7.6 | +10.3 | +7.7 | -15.3 | -1.1 | -1.7 | +6.7 |
| CIFAR-100-LT (IR 100) | BaCon | share of common neighbours | +0.3 | +0.3 | +0.1 | +0.3 | -0.9 | -0.7 | -0.3 | +1.7 | +0.4 |
| CIFAR-100-LT (IR 100) | BaCon | links instead of centres | +1.6 | +1.3 | +3.1 | +0.5 | +7.5 | +2.7 | -1.5 | -2.8 | -0.2 |
| CIFAR-100-LT (IR 100) | SimGCD | Multi-Prototype | -0.1 | -0.2 | +0.3 | -1.7 | -2.0 | -1.6 | +0.6 | -3.3 | +0.0 |
| CIFAR-100-LT (IR 100) | SimGCD | Tail-Aware (ratio to the smaller side) | +3.1 | +4.0 | -0.6 | +2.5 | -4.7 | -4.2 | +2.6 | -2.2 | +3.8 |
| CIFAR-100-LT (IR 100) | SimGCD | Pseudo Known/Novel (anchors and room) | +6.6 | +8.0 | +0.7 | +10.6 | -5.1 | -17.5 | +3.3 | +2.8 | +8.8 |
| CIFAR-100-LT (IR 100) | SimGCD | room of the anchors alone | +3.2 | +4.3 | -1.1 | +7.6 | -1.2 | -10.3 | +3.1 | +3.9 | +3.2 |
| CIFAR-100-LT (IR 100) | SimGCD | share of common neighbours | +0.1 | +0.4 | -0.8 | +0.4 | -1.0 | -0.7 | +1.4 | -1.1 | -0.2 |
| CIFAR-100-LT (IR 100) | SimGCD | links instead of centres | +0.2 | -0.3 | +2.4 | -0.1 | -0.8 | -2.7 | +0.5 | -2.2 | -0.2 |
| CIFAR-100-LT (IR 100) | SelEx | Multi-Prototype | +0.0 | +0.6 | -2.4 | +0.3 | -4.2 | +2.9 | -0.4 | +1.1 | -1.0 |
| CIFAR-100-LT (IR 100) | SelEx | Tail-Aware (ratio to the smaller side) | +2.6 | +2.2 | +4.2 | +4.1 | +1.4 | -2.9 | +1.6 | -1.1 | +0.9 |
| CIFAR-100-LT (IR 100) | SelEx | Pseudo Known/Novel (anchors and room) | +10.8 | +11.9 | +6.7 | +20.5 | -2.5 | -19.1 | +0.4 | +1.1 | +11.7 |
| CIFAR-100-LT (IR 100) | SelEx | room of the anchors alone | +4.7 | +5.5 | +1.4 | +8.6 | -8.0 | -13.2 | +2.2 | +0.0 | +6.5 |
| CIFAR-100-LT (IR 100) | SelEx | share of common neighbours | -0.7 | -0.9 | -0.1 | -1.7 | +1.3 | -0.6 | +1.7 | +1.1 | -0.5 |
| CIFAR-100-LT (IR 100) | SelEx | links instead of centres | +0.7 | +0.2 | +2.7 | +0.6 | +1.0 | +0.5 | -0.6 | -1.1 | +0.0 |
| Herbarium 19 (IR 46) | BaCon | Multi-Prototype | +3.8 | +6.2 | +1.3 | +4.7 | +4.9 | +4.7 | -7.7 | -6.5 | +3.8 |
| Herbarium 19 (IR 46) | BaCon | Tail-Aware (ratio to the smaller side) | +12.8 | +7.2 | +18.3 | +10.6 | +12.8 | -14.8 | -6.2 | -14.6 | +15.9 |
| Herbarium 19 (IR 46) | BaCon | Pseudo Known/Novel (anchors and room) | +9.4 | +21.1 | -2.3 | +9.5 | -3.0 | -0.0 | +0.3 | +1.1 | +5.6 |
| Herbarium 19 (IR 46) | BaCon | room of the anchors alone | +2.5 | +4.4 | +0.6 | +2.2 | +1.3 | -0.7 | +0.0 | -1.2 | +2.0 |
| Herbarium 19 (IR 46) | BaCon | share of common neighbours | +1.3 | +0.5 | +2.0 | +1.1 | +1.3 | -0.8 | -0.9 | -1.5 | +1.1 |
| Herbarium 19 (IR 46) | BaCon | links instead of centres | +6.0 | +2.8 | +9.3 | +7.2 | +11.0 | -3.0 | -3.2 | -8.7 | +4.7 |
| Herbarium 19 (IR 46) | SimGCD | Multi-Prototype | +2.8 | +5.9 | -0.2 | +2.3 | +0.4 | +4.1 | -6.4 | -5.9 | +3.0 |
| Herbarium 19 (IR 46) | SimGCD | Tail-Aware (ratio to the smaller side) | +6.8 | +7.9 | +5.7 | +5.8 | +3.0 | -0.9 | -3.1 | -5.5 | +4.8 |
| Herbarium 19 (IR 46) | SimGCD | Pseudo Known/Novel (anchors and room) | +5.8 | +12.2 | -0.7 | +7.2 | -1.2 | -2.7 | -1.0 | -1.4 | +6.1 |
| Herbarium 19 (IR 46) | SimGCD | room of the anchors alone | +3.2 | +6.1 | +0.3 | +3.5 | -0.7 | -3.3 | -0.5 | -0.5 | +3.9 |
| Herbarium 19 (IR 46) | SimGCD | share of common neighbours | +0.1 | -0.2 | +0.4 | +0.3 | +0.0 | -0.3 | +0.2 | -0.8 | -0.1 |
| Herbarium 19 (IR 46) | SimGCD | links instead of centres | +2.4 | +1.0 | +3.8 | +3.0 | +3.4 | -1.9 | +0.0 | -2.6 | +1.2 |
| Herbarium 19 (IR 46) | BaCon, 200 epochs | Multi-Prototype | +5.2 | +8.1 | +2.3 | +5.5 | +5.2 | +3.9 | -8.5 | -7.6 | +5.4 |
| Herbarium 19 (IR 46) | BaCon, 200 epochs | Tail-Aware (ratio to the smaller side) | +15.0 | +8.3 | +21.6 | +11.4 | +14.4 | -19.4 | -6.4 | -16.9 | +19.3 |
| Herbarium 19 (IR 46) | BaCon, 200 epochs | Pseudo Known/Novel (anchors and room) | +10.6 | +23.1 | -1.9 | +10.6 | -2.1 | +0.8 | -0.0 | +1.6 | +5.9 |
| Herbarium 19 (IR 46) | BaCon, 200 epochs | room of the anchors alone | +2.7 | +5.4 | -0.0 | +2.5 | -0.5 | -0.3 | -0.0 | -0.0 | +2.1 |
| Herbarium 19 (IR 46) | BaCon, 200 epochs | share of common neighbours | +1.5 | +0.0 | +2.9 | +2.1 | +2.7 | -1.4 | -0.1 | -3.0 | +0.9 |
| Herbarium 19 (IR 46) | BaCon, 200 epochs | links instead of centres | +9.2 | +4.3 | +14.1 | +8.7 | +13.1 | -6.3 | -5.2 | -12.0 | +8.6 |
| Herbarium 19 (IR 46) | SimGCD, 200 epochs | Multi-Prototype | +2.6 | +4.7 | +0.4 | +2.6 | +0.6 | +0.5 | -3.7 | -5.4 | +3.0 |
| Herbarium 19 (IR 46) | SimGCD, 200 epochs | Tail-Aware (ratio to the smaller side) | +2.1 | +1.0 | +3.2 | +3.1 | +3.8 | -1.7 | +0.2 | -4.2 | +1.4 |
| Herbarium 19 (IR 46) | SimGCD, 200 epochs | Pseudo Known/Novel (anchors and room) | +4.1 | +7.1 | +1.2 | +5.0 | -0.3 | -7.1 | -2.3 | -1.3 | +9.3 |
| Herbarium 19 (IR 46) | SimGCD, 200 epochs | room of the anchors alone | +2.2 | +4.4 | -0.1 | +2.8 | -1.5 | -3.9 | -0.8 | -1.3 | +4.7 |
| Herbarium 19 (IR 46) | SimGCD, 200 epochs | share of common neighbours | -0.1 | -0.3 | +0.1 | -0.1 | -0.1 | +0.3 | -0.4 | -0.3 | -0.1 |
| Herbarium 19 (IR 46) | SimGCD, 200 epochs | links instead of centres | +1.3 | -1.0 | +3.6 | +2.6 | +3.9 | -3.5 | +1.5 | -0.8 | +0.6 |
| Herbarium 19 (IR 46) | BaCon slow | Multi-Prototype | +4.8 | +7.2 | +2.4 | +5.1 | +5.9 | +4.9 | -8.8 | -8.3 | +4.7 |
| Herbarium 19 (IR 46) | BaCon slow | Tail-Aware (ratio to the smaller side) | +13.2 | +7.0 | +19.3 | +9.8 | +13.2 | -15.2 | -7.6 | -14.8 | +16.9 |
| Herbarium 19 (IR 46) | BaCon slow | Pseudo Known/Novel (anchors and room) | +9.4 | +21.0 | -2.2 | +10.2 | -2.3 | +2.3 | -1.3 | +2.3 | +4.7 |
| Herbarium 19 (IR 46) | BaCon slow | room of the anchors alone | +2.7 | +4.1 | +1.3 | +1.9 | +0.6 | -0.2 | -1.4 | -0.3 | +2.6 |
| Herbarium 19 (IR 46) | BaCon slow | share of common neighbours | +1.0 | -0.6 | +2.6 | +0.9 | +1.5 | -1.7 | -0.4 | -2.7 | +1.1 |
| Herbarium 19 (IR 46) | BaCon slow | links instead of centres | +8.4 | +4.2 | +12.5 | +7.8 | +10.9 | -4.7 | -4.9 | -9.4 | +7.1 |
| Herbarium 19 (IR 46) | SimGCD slow | Multi-Prototype | +3.8 | +7.1 | +0.5 | +3.0 | +1.3 | +3.2 | -7.2 | -6.4 | +4.5 |
| Herbarium 19 (IR 46) | SimGCD slow | Tail-Aware (ratio to the smaller side) | +7.1 | +7.3 | +6.8 | +6.8 | +5.4 | -1.5 | -4.2 | -6.9 | +5.7 |
| Herbarium 19 (IR 46) | SimGCD slow | Pseudo Known/Novel (anchors and room) | +6.0 | +12.2 | -0.1 | +7.7 | -0.1 | -5.0 | -1.1 | -2.3 | +7.9 |
| Herbarium 19 (IR 46) | SimGCD slow | room of the anchors alone | +3.1 | +5.8 | +0.3 | +3.0 | -0.7 | -3.5 | -2.1 | -1.5 | +5.2 |
| Herbarium 19 (IR 46) | SimGCD slow | share of common neighbours | +0.3 | +0.3 | +0.3 | +0.6 | +0.8 | +0.0 | -0.0 | -0.3 | -0.1 |
| Herbarium 19 (IR 46) | SimGCD slow | links instead of centres | +3.3 | +2.8 | +3.7 | +3.0 | +1.3 | -0.7 | -1.1 | -2.3 | +1.5 |
| CIFAR-100-LT (IR 50) | BaCon | Multi-Prototype | +2.1 | +2.6 | -0.2 | +1.3 | -3.4 | +0.8 | -0.4 | -0.6 | +0.5 |
| CIFAR-100-LT (IR 50) | BaCon | Tail-Aware (ratio to the smaller side) | +4.2 | +3.2 | +8.4 | +5.1 | +1.9 | +0.2 | -2.8 | -7.8 | +1.4 |
| CIFAR-100-LT (IR 50) | BaCon | Pseudo Known/Novel (anchors and room) | +11.2 | +13.6 | +1.6 | +22.9 | -18.1 | -21.9 | +4.6 | +5.0 | +10.0 |
| CIFAR-100-LT (IR 50) | BaCon | room of the anchors alone | +3.1 | +4.1 | -0.6 | +5.1 | -13.3 | -12.4 | +3.0 | +3.9 | +4.1 |
| CIFAR-100-LT (IR 50) | BaCon | share of common neighbours | +0.0 | +0.1 | -0.2 | +0.1 | +0.4 | +1.3 | -1.9 | +0.6 | +0.3 |
| CIFAR-100-LT (IR 50) | BaCon | links instead of centres | +0.8 | +0.6 | +1.4 | +0.5 | +0.0 | +3.0 | -0.1 | -4.4 | -0.9 |
| Cars (IR 10) | BaCon | Multi-Prototype | +4.7 | +7.0 | +2.4 | +4.6 | +2.5 | +1.0 | -3.2 | -4.1 | +3.6 |
| Cars (IR 10) | BaCon | Tail-Aware (ratio to the smaller side) | +3.0 | +3.0 | +3.0 | +3.0 | +2.3 | -1.4 | -1.3 | -1.8 | +2.5 |
| Cars (IR 10) | BaCon | Pseudo Known/Novel (anchors and room) | +7.9 | +17.6 | -1.7 | +10.0 | -6.6 | -4.2 | +3.4 | +3.5 | +5.1 |
| Cars (IR 10) | BaCon | room of the anchors alone | +1.0 | +2.6 | -0.7 | +0.6 | -1.3 | -1.4 | +1.6 | +1.7 | +0.6 |
| Cars (IR 10) | BaCon | share of common neighbours | +0.5 | +0.4 | +0.7 | +1.0 | +0.7 | -0.5 | -0.2 | -1.6 | +0.4 |
| Cars (IR 10) | BaCon | links instead of centres | +5.2 | +4.5 | +6.0 | +3.1 | +3.3 | +1.6 | -7.4 | -5.0 | +5.2 |
| Cars (IR 10) | SimGCD | Multi-Prototype | +3.3 | +4.7 | +1.9 | +4.8 | +3.9 | +1.5 | -2.4 | -4.8 | +1.8 |
| Cars (IR 10) | SimGCD | Tail-Aware (ratio to the smaller side) | +2.6 | +3.0 | +2.3 | +3.9 | +3.5 | -1.0 | -1.1 | -1.4 | +2.5 |
| Cars (IR 10) | SimGCD | Pseudo Known/Novel (anchors and room) | +3.9 | +7.9 | -0.1 | +5.2 | -5.7 | -7.8 | +4.6 | +2.8 | +3.5 |
| Cars (IR 10) | SimGCD | room of the anchors alone | +1.2 | +3.1 | -0.7 | +1.5 | -0.7 | -2.1 | +2.0 | +0.6 | +1.0 |
| Cars (IR 10) | SimGCD | share of common neighbours | -0.6 | -1.0 | -0.3 | -1.2 | -0.1 | -0.4 | +0.4 | +0.2 | -0.1 |
| Cars (IR 10) | SimGCD | links instead of centres | +3.2 | +1.7 | +4.8 | +1.1 | +3.3 | +0.7 | -4.4 | -5.6 | +3.2 |
| Cars (IR 10) | BaCon slow | Multi-Prototype | +6.3 | +11.1 | +1.6 | +6.5 | +1.9 | -0.1 | -0.8 | -2.4 | +4.1 |
| Cars (IR 10) | BaCon slow | Tail-Aware (ratio to the smaller side) | +3.5 | +5.8 | +1.3 | +4.7 | +1.5 | -1.2 | +0.9 | +0.5 | +2.0 |
| Cars (IR 10) | BaCon slow | Pseudo Known/Novel (anchors and room) | +10.7 | +23.1 | -1.8 | +10.8 | -6.0 | -3.7 | +3.3 | +4.9 | +6.9 |
| Cars (IR 10) | BaCon slow | room of the anchors alone | +2.1 | +4.8 | -0.5 | +0.9 | -1.6 | -1.3 | +2.3 | +2.2 | +1.0 |
| Cars (IR 10) | BaCon slow | share of common neighbours | -0.2 | -0.1 | -0.3 | -0.7 | -2.0 | -1.7 | +1.4 | +2.0 | +0.1 |
| Cars (IR 10) | BaCon slow | links instead of centres | +4.8 | +5.4 | +4.2 | +3.4 | +0.6 | -0.5 | -3.2 | -3.5 | +4.3 |
| Cars (IR 10) | SimGCD slow | Multi-Prototype | +4.2 | +5.8 | +2.5 | +8.1 | +8.1 | +3.0 | -3.0 | -5.6 | +1.7 |
| Cars (IR 10) | SimGCD slow | Tail-Aware (ratio to the smaller side) | +3.3 | +3.0 | +3.6 | +5.3 | +5.0 | -1.5 | -1.0 | -3.3 | +2.4 |
| Cars (IR 10) | SimGCD slow | Pseudo Known/Novel (anchors and room) | +5.9 | +11.5 | +0.3 | +9.9 | +0.4 | -3.6 | +2.5 | +1.7 | +3.8 |
| Cars (IR 10) | SimGCD slow | room of the anchors alone | +2.4 | +5.1 | -0.3 | +2.8 | -1.4 | -0.8 | +0.6 | +1.2 | +1.5 |
| Cars (IR 10) | SimGCD slow | share of common neighbours | +0.1 | +0.0 | +0.3 | +0.1 | -1.1 | -0.5 | -0.2 | +0.2 | +0.4 |
| Cars (IR 10) | SimGCD slow | links instead of centres | +3.3 | +2.0 | +4.6 | +2.4 | +3.7 | +0.1 | -2.7 | -3.5 | +2.6 |
| Aircraft (IR 10) | BaCon | Multi-Prototype | +1.6 | +3.2 | +0.1 | +3.3 | -0.0 | +1.9 | -1.8 | -2.5 | +0.7 |
| Aircraft (IR 10) | BaCon | Tail-Aware (ratio to the smaller side) | +3.0 | +1.3 | +4.7 | +4.2 | +3.0 | +1.0 | -3.5 | -4.8 | +1.9 |
| Aircraft (IR 10) | BaCon | Pseudo Known/Novel (anchors and room) | +4.5 | +10.5 | -1.5 | +8.6 | -6.0 | -2.7 | +2.4 | +2.3 | +2.7 |
| Aircraft (IR 10) | BaCon | room of the anchors alone | +0.9 | +3.2 | -1.4 | +0.5 | -4.7 | -1.9 | +2.2 | +2.9 | +1.1 |
| Aircraft (IR 10) | BaCon | share of common neighbours | -0.4 | -0.2 | -0.7 | -0.1 | -0.8 | -0.2 | +1.1 | -0.0 | -0.7 |
| Aircraft (IR 10) | BaCon | links instead of centres | +3.0 | -0.4 | +6.5 | +1.5 | +2.3 | +0.4 | -4.4 | -7.2 | +2.5 |
| Aircraft (IR 10) | SimGCD | Multi-Prototype | +2.1 | +2.9 | +1.4 | +6.2 | +4.4 | +2.7 | -3.1 | -2.7 | +0.5 |
| Aircraft (IR 10) | SimGCD | Tail-Aware (ratio to the smaller side) | +1.4 | +2.2 | +0.6 | +4.5 | +4.0 | +0.8 | +0.7 | +1.8 | -0.6 |
| Aircraft (IR 10) | SimGCD | Pseudo Known/Novel (anchors and room) | +2.8 | +5.8 | -0.1 | +9.3 | -3.9 | -5.2 | +2.2 | +2.0 | +2.3 |
| Aircraft (IR 10) | SimGCD | room of the anchors alone | +3.2 | +7.2 | -0.8 | +8.3 | -2.4 | -3.4 | +2.1 | +1.8 | +2.3 |
| Aircraft (IR 10) | SimGCD | share of common neighbours | -0.2 | +0.5 | -0.9 | +0.6 | +0.7 | +1.3 | -0.1 | +0.7 | -0.6 |
| Aircraft (IR 10) | SimGCD | links instead of centres | +0.8 | +0.8 | +0.9 | +2.3 | +2.2 | +1.9 | -1.0 | -0.7 | -0.5 |
| Aircraft (IR 10) | BaCon slow | Multi-Prototype | +2.7 | +7.5 | -2.0 | +0.3 | -3.6 | +2.3 | -1.5 | -4.0 | +2.2 |
| Aircraft (IR 10) | BaCon slow | Tail-Aware (ratio to the smaller side) | +3.3 | +0.9 | +5.7 | +3.6 | +6.2 | +0.8 | -3.0 | -8.4 | +1.6 |
| Aircraft (IR 10) | BaCon slow | Pseudo Known/Novel (anchors and room) | +3.9 | +10.7 | -2.8 | -1.7 | -11.3 | -3.4 | +2.4 | +3.1 | +4.4 |
| Aircraft (IR 10) | BaCon slow | room of the anchors alone | +1.3 | +4.7 | -2.0 | +0.1 | -4.0 | -0.3 | +1.6 | +1.1 | +1.0 |
| Aircraft (IR 10) | BaCon slow | share of common neighbours | +0.0 | -0.1 | +0.2 | -0.6 | +0.2 | +0.1 | -0.1 | -1.1 | +0.1 |
| Aircraft (IR 10) | BaCon slow | links instead of centres | +4.4 | +4.9 | +3.9 | +1.9 | +4.0 | +6.8 | -5.6 | -12.2 | +1.5 |
| Aircraft (IR 10) | SimGCD slow | Multi-Prototype | +0.3 | +3.0 | -2.5 | +3.4 | -3.1 | +1.7 | +0.9 | +2.4 | -1.6 |
| Aircraft (IR 10) | SimGCD slow | Tail-Aware (ratio to the smaller side) | +1.9 | +2.4 | +1.3 | +5.2 | +3.2 | -0.5 | +1.4 | +1.6 | -0.1 |
| Aircraft (IR 10) | SimGCD slow | Pseudo Known/Novel (anchors and room) | +1.8 | +5.8 | -2.3 | +6.5 | -8.1 | -6.2 | +4.8 | +6.9 | +1.4 |
| Aircraft (IR 10) | SimGCD slow | room of the anchors alone | +1.5 | +5.6 | -2.6 | +5.0 | -6.5 | -4.9 | +4.6 | +6.4 | +1.2 |
| Aircraft (IR 10) | SimGCD slow | share of common neighbours | +0.1 | +0.3 | -0.1 | +0.4 | -0.1 | -0.3 | +0.4 | +2.2 | +0.0 |
| Aircraft (IR 10) | SimGCD slow | links instead of centres | -0.2 | +0.6 | -1.0 | +0.5 | -2.5 | +0.1 | +2.7 | +3.3 | -1.8 |
| CUB (IR 10) | BaCon | Multi-Prototype | +3.4 | +6.6 | +0.2 | +3.9 | -0.6 | +0.9 | -0.9 | -3.3 | +2.0 |
| CUB (IR 10) | BaCon | Tail-Aware (ratio to the smaller side) | +8.5 | +7.9 | +9.1 | +9.1 | +10.1 | -2.9 | -5.3 | -10.9 | +8.3 |
| CUB (IR 10) | BaCon | Pseudo Known/Novel (anchors and room) | +6.8 | +13.9 | -0.2 | +10.9 | -6.8 | -3.0 | -0.7 | +1.4 | +5.8 |
| CUB (IR 10) | BaCon | room of the anchors alone | +0.6 | +1.4 | -0.3 | +1.2 | -0.8 | -0.1 | +0.2 | -0.1 | +0.3 |
| CUB (IR 10) | BaCon | share of common neighbours | +0.8 | +1.7 | -0.0 | +1.2 | -0.9 | -0.9 | +0.5 | -0.4 | +0.5 |
| CUB (IR 10) | BaCon | links instead of centres | +9.4 | +7.8 | +11.1 | +10.0 | +12.4 | -3.6 | -5.9 | -12.1 | +9.0 |
| CUB (IR 10) | SimGCD | Multi-Prototype | +1.5 | +3.9 | -1.0 | +5.7 | -0.9 | +0.6 | +1.0 | +1.6 | -1.3 |
| CUB (IR 10) | SimGCD | Tail-Aware (ratio to the smaller side) | +6.3 | +6.7 | +5.9 | +7.1 | +3.5 | -1.1 | -4.2 | -6.0 | +5.2 |
| CUB (IR 10) | SimGCD | Pseudo Known/Novel (anchors and room) | +4.5 | +7.4 | +1.6 | +7.3 | -6.0 | -7.6 | +1.9 | +3.1 | +4.3 |
| CUB (IR 10) | SimGCD | room of the anchors alone | +1.5 | +3.8 | -0.9 | +2.3 | -2.2 | +0.1 | +0.0 | +0.8 | +0.8 |
| CUB (IR 10) | SimGCD | share of common neighbours | +0.1 | +1.1 | -0.9 | -0.6 | -2.3 | -0.4 | +1.1 | +1.4 | -0.1 |
| CUB (IR 10) | SimGCD | links instead of centres | +6.2 | +5.7 | +6.6 | +6.6 | +3.1 | -0.0 | -5.3 | -6.7 | +4.8 |
| CUB (IR 10) | BaCon slow | Multi-Prototype | +3.4 | +7.6 | -0.7 | +3.5 | -1.9 | +1.4 | +0.4 | -3.9 | +1.0 |
| CUB (IR 10) | BaCon slow | Tail-Aware (ratio to the smaller side) | +9.7 | +6.5 | +12.9 | +13.3 | +20.0 | -1.5 | -8.0 | -15.4 | +8.9 |
| CUB (IR 10) | BaCon slow | Pseudo Known/Novel (anchors and room) | +12.2 | +19.4 | +5.1 | +18.2 | -0.2 | -5.8 | -1.7 | -4.2 | +9.7 |
| CUB (IR 10) | BaCon slow | room of the anchors alone | +2.5 | +3.6 | +1.5 | +4.3 | -0.3 | -1.3 | -0.2 | -0.8 | +1.7 |
| CUB (IR 10) | BaCon slow | share of common neighbours | +0.5 | +0.9 | +0.1 | +1.5 | +0.9 | +0.4 | -0.6 | -0.8 | +0.3 |
| CUB (IR 10) | BaCon slow | links instead of centres | +10.9 | +7.7 | +14.2 | +14.4 | +21.7 | -1.1 | -7.9 | -16.6 | +8.6 |
| CUB (IR 10) | SimGCD slow | Multi-Prototype | +2.1 | +3.9 | +0.2 | +4.1 | +3.5 | +1.1 | +0.8 | -3.6 | -0.5 |
| CUB (IR 10) | SimGCD slow | Tail-Aware (ratio to the smaller side) | +7.8 | +6.2 | +9.3 | +9.0 | +13.1 | -0.4 | -7.2 | -11.7 | +7.7 |
| CUB (IR 10) | SimGCD slow | Pseudo Known/Novel (anchors and room) | +13.8 | +19.2 | +8.4 | +16.3 | +0.8 | -10.3 | -1.5 | -6.2 | +12.2 |
| CUB (IR 10) | SimGCD slow | room of the anchors alone | +1.5 | +3.2 | -0.2 | +3.7 | -0.1 | +0.4 | -0.4 | +0.2 | +0.7 |
| CUB (IR 10) | SimGCD slow | share of common neighbours | +0.2 | -0.2 | +0.6 | -0.0 | -0.4 | -0.9 | -0.1 | -1.1 | +0.5 |
| CUB (IR 10) | SimGCD slow | links instead of centres | +7.0 | +6.1 | +7.8 | +7.8 | +11.0 | +0.8 | -5.6 | -10.4 | +5.6 |

### 1.5. Bảng `What a part changes, Test` (`full` trừ bản bỏ từng phần)

| set | features of | part | All | Old | New | Few | uFew | N->K | N->N' | starved | micro All |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ImageNet-100-LT (IR 213) | BaCon slow | Multi-Prototype | +1.6 | +2.2 | +1.0 | +0.2 | -1.1 | +0.3 | -1.2 | +0.2 | +1.6 |
| ImageNet-100-LT (IR 213) | BaCon slow | Tail-Aware (ratio to the smaller side) | +7.5 | +1.8 | +13.2 | +11.0 | +18.6 | -4.3 | -8.8 | -13.3 | +7.5 |
| ImageNet-100-LT (IR 213) | BaCon slow | Pseudo Known/Novel (anchors and room) | +4.9 | +8.2 | +1.7 | +6.9 | +2.0 | -1.3 | -0.3 | -4.2 | +4.9 |
| ImageNet-100-LT (IR 213) | BaCon slow | room of the anchors alone | +1.8 | +4.3 | -0.7 | +2.9 | -1.8 | -0.2 | +0.8 | +0.7 | +1.8 |
| ImageNet-100-LT (IR 213) | BaCon slow | share of common neighbours | +0.0 | -0.0 | +0.1 | -0.1 | -0.2 | -0.1 | -0.0 | +0.0 | +0.0 |
| ImageNet-100-LT (IR 213) | BaCon slow | links instead of centres | +7.2 | +1.9 | +12.5 | +7.6 | +11.7 | -1.5 | -11.1 | -11.3 | +7.2 |
| ImageNet-100-LT (IR 213) | SimGCD slow | Multi-Prototype | -0.8 | +2.8 | -4.4 | -0.6 | -6.6 | +4.5 | -0.1 | +3.6 | -0.8 |
| ImageNet-100-LT (IR 213) | SimGCD slow | Tail-Aware (ratio to the smaller side) | +3.9 | +0.8 | +7.1 | +4.4 | +7.9 | -2.1 | -4.9 | -7.1 | +3.9 |
| ImageNet-100-LT (IR 213) | SimGCD slow | Pseudo Known/Novel (anchors and room) | -0.8 | +3.5 | -5.0 | +2.6 | -6.6 | -0.4 | +5.5 | +2.9 | -0.8 |
| ImageNet-100-LT (IR 213) | SimGCD slow | room of the anchors alone | +0.4 | +3.6 | -2.7 | +0.7 | -4.7 | -1.2 | +4.0 | +0.0 | +0.4 |
| ImageNet-100-LT (IR 213) | SimGCD slow | share of common neighbours | -0.4 | -0.0 | -0.7 | +0.2 | +0.4 | +1.2 | -0.5 | -0.4 | -0.4 |
| ImageNet-100-LT (IR 213) | SimGCD slow | links instead of centres | +5.7 | +1.2 | +10.3 | +8.4 | +13.7 | -3.9 | -6.4 | -9.3 | +5.7 |
| ImageNet-100-LT (IR 213) | BaCon | Multi-Prototype | +2.6 | +2.1 | +3.1 | +1.4 | +1.3 | -0.1 | -3.0 | -0.7 | +2.6 |
| ImageNet-100-LT (IR 213) | BaCon | Tail-Aware (ratio to the smaller side) | +9.0 | +1.1 | +17.0 | +11.1 | +21.6 | -3.7 | -13.3 | -16.4 | +9.0 |
| ImageNet-100-LT (IR 213) | BaCon | Pseudo Known/Novel (anchors and room) | +2.9 | +3.9 | +2.0 | +4.2 | +3.1 | -1.3 | -0.7 | -2.9 | +2.9 |
| ImageNet-100-LT (IR 213) | BaCon | room of the anchors alone | +0.5 | +1.4 | -0.4 | +1.7 | +0.8 | -0.4 | +0.8 | +0.4 | +0.5 |
| ImageNet-100-LT (IR 213) | BaCon | share of common neighbours | +0.1 | +0.1 | -0.0 | +0.3 | +0.3 | +0.0 | -0.0 | -0.7 | +0.1 |
| ImageNet-100-LT (IR 213) | BaCon | links instead of centres | +10.9 | +0.7 | +21.0 | +12.7 | +24.5 | -1.2 | -19.9 | -18.9 | +10.9 |
| ImageNet-100-LT (IR 213) | SimGCD | Multi-Prototype | +3.8 | +2.8 | +4.8 | +0.7 | -4.1 | +0.7 | -5.5 | -1.8 | +3.8 |
| ImageNet-100-LT (IR 213) | SimGCD | Tail-Aware (ratio to the smaller side) | +7.9 | +1.3 | +14.4 | +9.6 | +14.9 | -7.3 | -7.1 | -12.9 | +7.9 |
| ImageNet-100-LT (IR 213) | SimGCD | Pseudo Known/Novel (anchors and room) | +0.1 | +0.1 | +0.1 | -0.4 | -4.7 | -1.5 | +1.4 | +0.2 | +0.1 |
| ImageNet-100-LT (IR 213) | SimGCD | room of the anchors alone | +2.5 | +2.8 | +2.3 | +0.6 | -1.4 | -3.6 | +1.3 | -2.7 | +2.5 |
| ImageNet-100-LT (IR 213) | SimGCD | share of common neighbours | -0.0 | +0.1 | -0.1 | -0.7 | -1.3 | +0.4 | -0.3 | -0.4 | -0.0 |
| ImageNet-100-LT (IR 213) | SimGCD | links instead of centres | +9.0 | +0.9 | +17.1 | +11.0 | +18.7 | -6.6 | -10.4 | -18.7 | +9.0 |
| CIFAR-100-LT (IR 100) | BaCon slow | Multi-Prototype | +2.2 | +2.0 | +2.6 | +1.5 | +0.2 | -1.2 | -1.4 | -3.9 | +2.2 |
| CIFAR-100-LT (IR 100) | BaCon slow | Tail-Aware (ratio to the smaller side) | +4.7 | +2.1 | +15.2 | +5.9 | +11.2 | -5.7 | -9.5 | -17.2 | +4.7 |
| CIFAR-100-LT (IR 100) | BaCon slow | Pseudo Known/Novel (anchors and room) | +8.8 | +8.7 | +9.0 | +13.1 | +7.6 | -9.8 | +0.7 | -7.8 | +8.8 |
| CIFAR-100-LT (IR 100) | BaCon slow | room of the anchors alone | +2.6 | +1.0 | +8.8 | +4.6 | +9.1 | -7.9 | -0.9 | -9.4 | +2.6 |
| CIFAR-100-LT (IR 100) | BaCon slow | share of common neighbours | +0.4 | +0.1 | +1.5 | -0.1 | +0.5 | -0.5 | -1.0 | -0.6 | +0.4 |
| CIFAR-100-LT (IR 100) | BaCon slow | links instead of centres | +3.3 | +1.5 | +10.6 | +3.6 | +5.0 | -3.1 | -7.5 | -11.1 | +3.3 |
| CIFAR-100-LT (IR 100) | SimGCD slow | Multi-Prototype | +2.9 | +3.8 | -0.3 | +4.8 | +1.3 | +0.6 | -0.3 | -1.1 | +2.9 |
| CIFAR-100-LT (IR 100) | SimGCD slow | Tail-Aware (ratio to the smaller side) | +5.6 | +2.8 | +16.9 | +7.6 | +20.6 | -9.2 | -7.8 | -18.3 | +5.6 |
| CIFAR-100-LT (IR 100) | SimGCD slow | Pseudo Known/Novel (anchors and room) | +6.0 | +6.2 | +5.0 | +9.6 | +7.5 | -4.6 | -0.4 | -5.0 | +6.0 |
| CIFAR-100-LT (IR 100) | SimGCD slow | room of the anchors alone | +2.4 | +1.4 | +6.5 | +3.1 | +3.2 | -5.0 | -1.5 | -7.8 | +2.4 |
| CIFAR-100-LT (IR 100) | SimGCD slow | share of common neighbours | +0.3 | +0.1 | +1.4 | +0.5 | +2.4 | -0.8 | -0.6 | -0.6 | +0.3 |
| CIFAR-100-LT (IR 100) | SimGCD slow | links instead of centres | +3.7 | +1.8 | +11.1 | +6.6 | +19.2 | -4.1 | -7.0 | -12.8 | +3.7 |
| CIFAR-100-LT (IR 100) | BaCon | Multi-Prototype | +3.4 | +3.1 | +4.8 | +3.6 | -0.9 | -2.6 | -2.2 | -7.2 | +3.4 |
| CIFAR-100-LT (IR 100) | BaCon | Tail-Aware (ratio to the smaller side) | +8.8 | +2.5 | +34.2 | +8.5 | +25.0 | -21.3 | -12.9 | -37.2 | +8.8 |
| CIFAR-100-LT (IR 100) | BaCon | Pseudo Known/Novel (anchors and room) | +4.5 | +3.2 | +9.6 | +3.6 | +10.3 | -9.3 | -0.3 | -11.1 | +4.5 |
| CIFAR-100-LT (IR 100) | BaCon | room of the anchors alone | +1.8 | +0.6 | +6.5 | +0.8 | +1.7 | -5.9 | -0.6 | -7.8 | +1.8 |
| CIFAR-100-LT (IR 100) | BaCon | share of common neighbours | +0.4 | +0.5 | -0.0 | -0.1 | -2.1 | -0.3 | +0.3 | +0.0 | +0.4 |
| CIFAR-100-LT (IR 100) | BaCon | links instead of centres | +5.8 | +2.7 | +18.1 | +5.5 | +8.2 | -9.5 | -8.6 | -22.2 | +5.8 |
| CIFAR-100-LT (IR 100) | SimGCD | Multi-Prototype | +3.2 | +3.9 | +0.3 | +6.9 | -3.3 | +0.9 | -1.2 | -0.6 | +3.2 |
| CIFAR-100-LT (IR 100) | SimGCD | Tail-Aware (ratio to the smaller side) | +5.9 | +1.2 | +24.6 | +6.4 | +21.5 | -18.3 | -6.3 | -22.8 | +5.9 |
| CIFAR-100-LT (IR 100) | SimGCD | Pseudo Known/Novel (anchors and room) | +2.8 | +2.0 | +6.1 | +3.4 | -0.8 | -8.1 | +2.0 | -6.1 | +2.8 |
| CIFAR-100-LT (IR 100) | SimGCD | room of the anchors alone | +3.5 | +2.2 | +8.7 | +1.2 | +0.2 | -9.0 | +0.3 | -12.8 | +3.5 |
| CIFAR-100-LT (IR 100) | SimGCD | share of common neighbours | +1.0 | +0.7 | +2.1 | +0.5 | +2.2 | -1.5 | -0.6 | -2.8 | +1.0 |
| CIFAR-100-LT (IR 100) | SimGCD | links instead of centres | +4.3 | +2.0 | +13.4 | +6.5 | +8.4 | -7.4 | -5.9 | -15.6 | +4.3 |
| CIFAR-100-LT (IR 100) | SelEx | Multi-Prototype | +1.8 | +2.5 | -1.1 | +4.1 | -0.5 | +1.4 | -0.3 | +0.6 | +1.8 |
| CIFAR-100-LT (IR 100) | SelEx | Tail-Aware (ratio to the smaller side) | +7.2 | +3.6 | +21.7 | +11.6 | +14.4 | -14.1 | -7.6 | -20.6 | +7.2 |
| CIFAR-100-LT (IR 100) | SelEx | Pseudo Known/Novel (anchors and room) | +3.3 | +3.4 | +2.7 | +5.6 | -5.8 | -2.9 | +0.2 | -3.3 | +3.3 |
| CIFAR-100-LT (IR 100) | SelEx | room of the anchors alone | +1.9 | +1.3 | +4.6 | +3.4 | -3.0 | -4.2 | -0.4 | -8.3 | +1.9 |
| CIFAR-100-LT (IR 100) | SelEx | share of common neighbours | +0.2 | +0.4 | -0.7 | +0.6 | -1.2 | +0.1 | +0.6 | -0.0 | +0.2 |
| CIFAR-100-LT (IR 100) | SelEx | links instead of centres | +3.9 | +1.9 | +11.6 | +6.7 | +9.3 | -6.0 | -5.7 | -14.4 | +3.9 |
| CIFAR-100-LT (IR 50) | BaCon | Multi-Prototype | +3.3 | +3.4 | +2.6 | +5.0 | -0.7 | -2.0 | -0.6 | -5.6 | +3.3 |
| CIFAR-100-LT (IR 50) | BaCon | Tail-Aware (ratio to the smaller side) | +6.0 | +1.4 | +24.2 | +5.4 | +16.7 | -13.7 | -10.5 | -30.6 | +6.0 |
| CIFAR-100-LT (IR 50) | BaCon | Pseudo Known/Novel (anchors and room) | +4.6 | +4.7 | +4.0 | +4.6 | -3.2 | -6.1 | +2.2 | -5.0 | +4.6 |
| CIFAR-100-LT (IR 50) | BaCon | room of the anchors alone | +1.4 | +0.7 | +3.9 | +0.8 | +0.1 | -5.2 | +1.2 | -5.0 | +1.4 |
| CIFAR-100-LT (IR 50) | BaCon | share of common neighbours | +0.2 | -0.1 | +1.6 | +0.7 | +2.5 | -1.4 | -0.1 | -2.2 | +0.2 |
| CIFAR-100-LT (IR 50) | BaCon | links instead of centres | +4.3 | +1.7 | +14.6 | +3.7 | +4.8 | -8.5 | -6.1 | -16.7 | +4.3 |
| Cars (IR 10) | BaCon | Multi-Prototype | +5.6 | +8.1 | +3.2 | +6.3 | +4.6 | -0.1 | -2.9 | -1.6 | +5.5 |
| Cars (IR 10) | BaCon | Tail-Aware (ratio to the smaller side) | +11.7 | +3.9 | +19.5 | +10.8 | +15.1 | -11.3 | -7.8 | -17.8 | +11.5 |
| Cars (IR 10) | BaCon | Pseudo Known/Novel (anchors and room) | +4.1 | +8.4 | -0.1 | +2.7 | -1.0 | -1.6 | +1.7 | -1.0 | +3.9 |
| Cars (IR 10) | BaCon | room of the anchors alone | +1.0 | +1.4 | +0.5 | +0.4 | -1.1 | -2.3 | +1.9 | -1.0 | +0.8 |
| Cars (IR 10) | BaCon | share of common neighbours | +0.6 | +0.7 | +0.6 | +0.8 | +0.5 | +0.3 | -0.9 | -0.7 | +0.6 |
| Cars (IR 10) | BaCon | links instead of centres | +12.0 | +6.0 | +18.0 | +12.2 | +14.1 | -7.5 | -10.1 | -19.0 | +11.9 |
| Cars (IR 10) | SimGCD | Multi-Prototype | +3.8 | +5.6 | +2.0 | +4.4 | +3.3 | +0.8 | -2.8 | -0.6 | +3.8 |
| Cars (IR 10) | SimGCD | Tail-Aware (ratio to the smaller side) | +10.8 | +4.2 | +17.4 | +14.8 | +19.1 | -13.6 | -3.5 | -14.9 | +10.6 |
| Cars (IR 10) | SimGCD | Pseudo Known/Novel (anchors and room) | +1.8 | +2.7 | +1.0 | +1.3 | -1.2 | -1.9 | +0.9 | -1.5 | +1.7 |
| Cars (IR 10) | SimGCD | room of the anchors alone | +1.6 | +2.3 | +0.8 | +1.2 | -1.5 | -1.0 | +0.3 | -1.0 | +1.4 |
| Cars (IR 10) | SimGCD | share of common neighbours | +0.8 | +0.5 | +1.0 | +1.3 | +2.1 | +0.3 | -1.4 | -0.1 | +0.7 |
| Cars (IR 10) | SimGCD | links instead of centres | +7.9 | +4.5 | +11.3 | +12.1 | +15.5 | -3.2 | -7.8 | -8.7 | +7.7 |
| Cars (IR 10) | BaCon slow | Multi-Prototype | +6.2 | +8.5 | +3.9 | +7.9 | +5.4 | -0.3 | -3.5 | -2.9 | +6.1 |
| Cars (IR 10) | BaCon slow | Tail-Aware (ratio to the smaller side) | +9.0 | +2.8 | +15.1 | +10.3 | +12.9 | -9.9 | -5.0 | -14.7 | +8.8 |
| Cars (IR 10) | BaCon slow | Pseudo Known/Novel (anchors and room) | +3.8 | +9.0 | -1.3 | +2.8 | -2.9 | -2.3 | +3.5 | +0.8 | +3.8 |
| Cars (IR 10) | BaCon slow | room of the anchors alone | +1.2 | +1.7 | +0.7 | +2.5 | +0.3 | -3.2 | +2.5 | +0.3 | +1.1 |
| Cars (IR 10) | BaCon slow | share of common neighbours | +0.4 | +0.3 | +0.5 | +1.0 | +0.7 | -0.3 | -0.1 | -0.5 | +0.4 |
| Cars (IR 10) | BaCon slow | links instead of centres | +13.4 | +8.0 | +18.8 | +15.0 | +13.9 | -7.4 | -11.0 | -18.6 | +13.0 |
| Cars (IR 10) | SimGCD slow | Multi-Prototype | +4.5 | +5.7 | +3.3 | +5.0 | +4.3 | +0.7 | -3.8 | -3.3 | +4.5 |
| Cars (IR 10) | SimGCD slow | Tail-Aware (ratio to the smaller side) | +9.2 | +3.2 | +15.1 | +12.3 | +17.2 | -6.7 | -8.4 | -13.4 | +9.1 |
| Cars (IR 10) | SimGCD slow | Pseudo Known/Novel (anchors and room) | +2.4 | +4.3 | +0.4 | +1.3 | -1.1 | -1.0 | +0.6 | -3.6 | +2.2 |
| Cars (IR 10) | SimGCD slow | room of the anchors alone | +1.9 | +2.2 | +1.5 | +0.7 | -1.2 | -2.0 | +0.5 | -4.3 | +1.8 |
| Cars (IR 10) | SimGCD slow | share of common neighbours | +1.1 | +0.2 | +1.9 | +1.7 | +2.5 | -0.7 | -1.2 | -1.7 | +1.1 |
| Cars (IR 10) | SimGCD slow | links instead of centres | +8.9 | +4.2 | +13.6 | +13.9 | +17.5 | -3.1 | -10.0 | -12.2 | +8.7 |
| Aircraft (IR 10) | BaCon | Multi-Prototype | +2.4 | +5.6 | -0.9 | -0.0 | -3.8 | +2.8 | -1.9 | -4.7 | +2.4 |
| Aircraft (IR 10) | BaCon | Tail-Aware (ratio to the smaller side) | +6.8 | +2.7 | +10.8 | +8.4 | +10.2 | -3.6 | -7.2 | -15.2 | +6.7 |
| Aircraft (IR 10) | BaCon | Pseudo Known/Novel (anchors and room) | +4.0 | +6.8 | +1.1 | +3.8 | +0.1 | -4.4 | +3.2 | -3.1 | +4.0 |
| Aircraft (IR 10) | BaCon | room of the anchors alone | +1.7 | +2.0 | +1.3 | +2.6 | +0.4 | -4.1 | +2.8 | -2.1 | +1.6 |
| Aircraft (IR 10) | BaCon | share of common neighbours | +0.3 | +0.7 | -0.1 | +0.9 | -0.1 | +0.2 | -0.1 | -0.7 | +0.3 |
| Aircraft (IR 10) | BaCon | links instead of centres | +6.3 | +2.4 | +10.1 | +6.2 | +7.2 | -2.2 | -7.8 | -16.7 | +6.2 |
| Aircraft (IR 10) | SimGCD | Multi-Prototype | +0.7 | +2.0 | -0.6 | +2.2 | -0.7 | +2.0 | -1.3 | +0.7 | +0.7 |
| Aircraft (IR 10) | SimGCD | Tail-Aware (ratio to the smaller side) | +5.5 | +0.7 | +10.3 | +10.2 | +17.4 | -4.9 | -5.3 | -11.6 | +5.5 |
| Aircraft (IR 10) | SimGCD | Pseudo Known/Novel (anchors and room) | +0.6 | +1.9 | -0.7 | +2.2 | +1.2 | -1.4 | +2.1 | +1.8 | +0.6 |
| Aircraft (IR 10) | SimGCD | room of the anchors alone | +0.5 | +1.5 | -0.6 | +2.9 | +2.5 | +0.7 | -0.1 | -0.7 | +0.5 |
| Aircraft (IR 10) | SimGCD | share of common neighbours | -0.2 | -0.1 | -0.3 | -0.4 | -0.6 | +0.8 | -0.4 | +0.9 | -0.2 |
| Aircraft (IR 10) | SimGCD | links instead of centres | +3.6 | -0.1 | +7.2 | +9.9 | +16.4 | -2.1 | -5.0 | -9.3 | +3.5 |
| Aircraft (IR 10) | BaCon slow | Multi-Prototype | +3.2 | +6.1 | +0.4 | +1.4 | +0.7 | +1.9 | -2.3 | -0.9 | +3.3 |
| Aircraft (IR 10) | BaCon slow | Tail-Aware (ratio to the smaller side) | +5.2 | -0.5 | +10.8 | +9.9 | +15.5 | -6.8 | -3.9 | -9.6 | +5.1 |
| Aircraft (IR 10) | BaCon slow | Pseudo Known/Novel (anchors and room) | +4.7 | +7.6 | +1.8 | +3.6 | +1.3 | -4.5 | +2.7 | -0.4 | +4.7 |
| Aircraft (IR 10) | BaCon slow | room of the anchors alone | +2.3 | -1.4 | +6.0 | +1.9 | +5.8 | -9.2 | +3.2 | -6.9 | +2.3 |
| Aircraft (IR 10) | BaCon slow | share of common neighbours | +0.4 | +0.6 | +0.3 | +0.4 | -0.5 | -0.2 | -0.1 | -2.2 | +0.4 |
| Aircraft (IR 10) | BaCon slow | links instead of centres | +6.5 | +1.5 | +11.5 | +12.5 | +18.3 | -3.9 | -7.5 | -17.3 | +6.5 |
| Aircraft (IR 10) | SimGCD slow | Multi-Prototype | +1.5 | +2.6 | +0.4 | -0.8 | -2.9 | +0.5 | -1.0 | -2.7 | +1.5 |
| Aircraft (IR 10) | SimGCD slow | Tail-Aware (ratio to the smaller side) | +4.0 | +0.8 | +7.2 | +7.5 | +9.3 | -3.7 | -3.5 | -11.3 | +4.0 |
| Aircraft (IR 10) | SimGCD slow | Pseudo Known/Novel (anchors and room) | +2.1 | +2.7 | +1.4 | +2.1 | +2.4 | -2.6 | +1.2 | -0.4 | +2.1 |
| Aircraft (IR 10) | SimGCD slow | room of the anchors alone | +0.9 | +1.5 | +0.2 | +2.5 | +2.6 | -0.6 | +0.4 | -2.7 | +0.8 |
| Aircraft (IR 10) | SimGCD slow | share of common neighbours | +0.1 | -0.2 | +0.4 | +0.1 | -0.4 | -0.3 | -0.0 | -1.3 | +0.1 |
| Aircraft (IR 10) | SimGCD slow | links instead of centres | +3.5 | +0.5 | +6.5 | +6.4 | +8.9 | -3.1 | -3.4 | -12.4 | +3.5 |
| CUB (IR 10) | BaCon | Multi-Prototype | +3.8 | +5.7 | +1.9 | +2.0 | +0.6 | +1.1 | -2.9 | -1.5 | +3.6 |
| CUB (IR 10) | BaCon | Tail-Aware (ratio to the smaller side) | +8.4 | +3.2 | +13.6 | +9.8 | +14.0 | -7.3 | -6.2 | -11.3 | +8.1 |
| CUB (IR 10) | BaCon | Pseudo Known/Novel (anchors and room) | +3.2 | +2.6 | +3.8 | +2.9 | +4.5 | -3.8 | -0.1 | -5.5 | +3.1 |
| CUB (IR 10) | BaCon | room of the anchors alone | +2.3 | +0.7 | +3.9 | +2.0 | +4.1 | -4.1 | +0.1 | -5.0 | +2.3 |
| CUB (IR 10) | BaCon | share of common neighbours | +0.3 | +0.1 | +0.5 | +1.1 | +2.0 | -0.3 | -0.2 | -0.9 | +0.3 |
| CUB (IR 10) | BaCon | links instead of centres | +9.6 | +5.1 | +14.2 | +9.1 | +11.3 | -4.6 | -9.5 | -14.1 | +9.3 |
| CUB (IR 10) | SimGCD | Multi-Prototype | +2.9 | +3.5 | +2.3 | +3.7 | +1.5 | -0.7 | -1.6 | -2.0 | +2.9 |
| CUB (IR 10) | SimGCD | Tail-Aware (ratio to the smaller side) | +6.3 | +2.7 | +9.9 | +6.7 | +7.2 | -4.9 | -5.0 | -11.0 | +6.3 |
| CUB (IR 10) | SimGCD | Pseudo Known/Novel (anchors and room) | +1.3 | +0.1 | +2.4 | +2.0 | +2.2 | -3.8 | +1.2 | -3.7 | +1.4 |
| CUB (IR 10) | SimGCD | room of the anchors alone | +1.6 | +0.7 | +2.4 | +2.4 | +2.0 | -3.1 | +0.6 | -4.8 | +1.6 |
| CUB (IR 10) | SimGCD | share of common neighbours | +0.2 | +0.4 | +0.1 | -0.3 | -0.5 | +0.1 | -0.2 | -0.2 | +0.2 |
| CUB (IR 10) | SimGCD | links instead of centres | +5.9 | +2.9 | +8.9 | +7.9 | +9.3 | -3.1 | -5.9 | -8.8 | +6.0 |
| CUB (IR 10) | BaCon slow | Multi-Prototype | +3.2 | +6.6 | -0.1 | +2.5 | -1.9 | +0.0 | +0.2 | -0.4 | +3.2 |
| CUB (IR 10) | BaCon slow | Tail-Aware (ratio to the smaller side) | +6.3 | +3.3 | +9.3 | +6.4 | +9.6 | -6.0 | -3.3 | -8.6 | +6.2 |
| CUB (IR 10) | BaCon slow | Pseudo Known/Novel (anchors and room) | +4.0 | +4.9 | +3.2 | +2.3 | +2.3 | -4.0 | +0.6 | -5.0 | +4.1 |
| CUB (IR 10) | BaCon slow | room of the anchors alone | +2.1 | +0.9 | +3.4 | +1.6 | +3.3 | -4.9 | +1.3 | -4.4 | +2.3 |
| CUB (IR 10) | BaCon slow | share of common neighbours | +0.1 | +0.2 | +0.1 | +0.6 | +1.1 | -0.1 | +0.0 | -0.7 | +0.2 |
| CUB (IR 10) | BaCon slow | links instead of centres | +6.9 | +5.5 | +8.4 | +6.5 | +8.0 | -3.8 | -4.2 | -7.7 | +6.6 |
| CUB (IR 10) | SimGCD slow | Multi-Prototype | +2.8 | +4.8 | +0.8 | +2.1 | -0.9 | +0.2 | -1.1 | +0.9 | +2.7 |
| CUB (IR 10) | SimGCD slow | Tail-Aware (ratio to the smaller side) | +4.9 | +1.9 | +8.0 | +5.4 | +8.2 | -4.2 | -3.7 | -6.3 | +4.8 |
| CUB (IR 10) | SimGCD slow | Pseudo Known/Novel (anchors and room) | +3.0 | +2.9 | +3.2 | +2.4 | +2.7 | -3.9 | +0.3 | -3.7 | +3.1 |
| CUB (IR 10) | SimGCD slow | room of the anchors alone | +2.5 | +1.5 | +3.4 | +3.0 | +3.2 | -3.7 | -0.0 | -4.1 | +2.6 |
| CUB (IR 10) | SimGCD slow | share of common neighbours | -0.0 | -0.1 | +0.1 | -0.4 | -0.3 | -0.2 | +0.1 | -0.1 | -0.0 |
| CUB (IR 10) | SimGCD slow | links instead of centres | +4.5 | +4.0 | +5.0 | +4.8 | +5.6 | -1.5 | -3.4 | -3.2 | +4.3 |

---

## 2. Đếm tác động của Tail-Aware (`-ratio`) trên mọi cặp `(tập, host)` — Tách riêng `D_U` và `Test`

*Đo từ `full (+tail)` trừ `-ratio` (`What a part changes`). `starved < 0`, `New > 0`, `uFew > 0` là cải thiện.*

| Tập tách | Tổng cặp `(tập, host)` | Giảm `starved` (`< 0`) | Tăng `New` (`> 0`) | Tăng `uFew` (`> 0`) | Đối chiếu Vòng 1 |
|---|---:|---:|---:|---:|---|
| **`D_U`** | **28** | **23 / 28** (`82.1%`) | **26 / 28** (`92.9%`) | **24 / 28** (`85.7%`) | Vòng 1: `17/20`, `18/20`, `15/20` |
| **`Test`** | **22** | **22 / 22** (`100.0%`) | **22 / 22** (`100.0%`) | **22 / 22** (`100.0%`) | Vòng 1: `16/16`, `16/16`, `16/16` |

- **Các ngoại lệ trên `D_U` (tính theo trung bình chính xác từ `ablation_scores.csv`):**
  - Không giảm `starved` (`5/28` cặp): `Aircraft / SimGCD (+1.8)`, `Aircraft / SimGCD slow (+1.6)`, `CIFAR-100-LT IR 100 / BaCon slow (+0.6)`, `CIFAR-100-LT IR 100 / SimGCD slow (+1.7)`, `Cars / BaCon slow (+0.5)`.
  - Không tăng `New` (`2/28` cặp): `CIFAR-100-LT IR 100 / SimGCD (-0.6)`, `ImageNet-100-LT / SimGCD (-0.4)`.
  - Không tăng `uFew` (`4/28` cặp): `CIFAR-100-LT IR 100 / BaCon slow (-3.4)`, `CIFAR-100-LT IR 100 / SimGCD (-4.7)`, `ImageNet-100-LT / BaCon slow (-5.1)`, `ImageNet-100-LT / SimGCD (-1.3)`.
- **Trên `Test` (`22/22` cặp):** **Không có bất kỳ ngoại lệ nào** — `Tail-Aware (-ratio)` giảm `starved`, tăng `New` và tăng `uFew` (đồng thời tăng `All` từ `+3.9` đến `+11.7`) ở **100% cặp `(tập, host)`**.
- *(Đối chiếu thêm trên `28` cặp `D_U` cho hai thành phần kia để thống nhất câu chữ: `Multi-Prototype` giảm `starved` ở **23/28** cặp và tăng `All` ở **27/28** cặp; `room of the anchors alone` tăng `All` ở **28/28** cặp và giảm `N->K` ở **26/28** cặp, nhưng làm `uFew` trên `D_U` thấp đi ở **24/28** cặp.)*

---

## 3. Herbarium 19 — Bản 50 epoch vs 200 epoch (đủ 3 seed) và `slow` (1 seed)

*(Herbarium không có tập `Test` riêng; báo cáo đầy đủ cả **class-average `All`** và **image-average `micro All`** trên `D_U`.)*

### 3.1. `Build-up` và `Take one part out` (Class-average `All` và Image-average `micro All`)

| Host Herbarium (`D_U`) | Seed | k-means (cls / img) | Full MNG (cls / img) | −Multi (cls / img) | −Tail-Aware `-ratio` (cls / img) | −Pseudo K/N `-known` (cls / img) | −Room `-room` (cls / img) | −Shared `-shared` (cls / img) | −Neigh `-neighbours` (cls / img) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **BaCon, 50 epochs** | 3 | 37.8 / 37.3 | **51.1 / 55.1** | +3.8 / +3.8 | **+12.8 / +15.9** | +9.4 / +5.6 | +2.5 / +2.0 | +1.3 / +1.1 | +6.0 / +4.7 |
| **SimGCD, 50 epochs** | 3 | 43.9 / 43.4 | **51.6 / 56.3** | +2.8 / +3.0 | **+6.8 / +4.8** | +5.8 / +6.1 | +3.2 / +3.9 | +0.1 / -0.1 | +2.4 / +1.2 |
| **BaCon, 200 epochs** | 3 | 39.1 / 38.6 | **56.4 / 61.2** | +5.2 / +5.4 | **+15.0 / +19.3** | +10.6 / +5.9 | +2.7 / +2.1 | +1.5 / +0.9 | +9.2 / +8.6 |
| **SimGCD, 200 epochs** | 3 | 47.3 / 47.8 | **52.8 / 59.6** | +2.6 / +3.0 | **+2.1 / +1.4** | +4.1 / +9.3 | +2.2 / +4.7 | -0.1 / -0.1 | +1.3 / +0.6 |
| BaCon slow (50 epochs) | 1 | 38.7 / 38.3 | 54.5 / 59.1 | +4.8 / +4.7 | +13.2 / +16.9 | +9.4 / +4.7 | +2.7 / +2.6 | +1.0 / +1.1 | +8.4 / +7.1 |
| SimGCD slow (50 epochs) | 1 | 44.9 / 43.6 | 53.7 / 58.6 | +3.8 / +4.5 | +7.1 / +5.7 | +6.0 / +7.9 | +3.1 / +5.2 | +0.3 / -0.1 | +3.3 / +1.5 |

### 3.2. Điểm nổi bật giữa bản 50 epoch và 200 epoch (3 seed)

- Trên **BaCon 200 epoch (3 seed)** — cấu hình khớp bảng chính Herbarium (`61.2` image-avg / `56.4` class-avg) — tác động của ba trụ cột chính còn **mạnh hơn bản 50 epoch**:
  - Bỏ **`Tail-Aware (-ratio)`** làm sụp **`-15.0` class-avg** và **`-19.3` image-avg** (`New` tụt `-21.6`, `uFew` tụt `-14.4`, `N->K` tăng `+19.4`, `starved` tăng `+16.9`!).
  - Bỏ **`Pseudo Known/Novel`** làm tụt **`-10.6` class-avg** (`Old` tụt `-23.1`), riêng **`room`** đóng góp `+2.7` class-avg (`+2.1` image-avg).
  - Bỏ **`Multi-Prototype`** làm tụt **`-5.2` class-avg** (`-5.4` image-avg), làm `starved` tăng `+7.6` và `N->N'` tăng `+8.5`.
- Trên **SimGCD 200 epoch (3 seed)** (`59.6` image-avg / `52.8` class-avg): cả 4 phần cần thiết vẫn dương vững (`Multi +2.6`, `Tail-Aware +2.1`, `Pseudo K/N +4.1`, `room +2.2`), riêng mức phụ thuộc vào `-ratio` giảm so với 50ep (`+6.8 → +2.1`) do đặc trưng SimGCD 200ep tự tách các lớp lớn tốt hơn, nhưng bỏ `-ratio` vẫn làm `starved` tăng `+4.2` và `uFew` giảm `-3.8`.
- **`share of common neighbours (-shared)` trên Herbarium:** chỉ dương ở mức nhỏ trên `BaCon` (`+1.3` ở 50ep, `+1.5` ở 200ep; image-avg chỉ `+1.1` / `+0.9`) và **gần như bằng 0 trên `SimGCD`** (`+0.1` ở 50ep, `-0.1` ở 200ep; image-avg `-0.1` ở cả hai).

---

## 4. Ý kiến của agent (Vòng 2)

### 4.1. Về kết quả `-shared` (trọng số láng giềng chung)
- **Kết quả toàn cục trên đủ 86 lượt xác nhận trọn vẹn nhận định của Claude từ 16 lượt thử:**
  - Trên **`D_U` (28 cặp)**: `full − (-shared)` dao động từ **`-0.73`** (`CIFAR-100-LT IR 100 / SelEx`) đến **`+1.47`** (`Herbarium / BaCon 200ep`), **trung bình chỉ `+0.18` điểm**. Chỉ **3/28** cặp đạt `>= +1.0` và cả 3 đều là `Herbarium / BaCon` (`50ep +1.26`, `slow +1.04`, `200ep +1.47`); toàn bộ 6 tập còn lại đều dưới `+0.8`, và ngay trên `Herbarium / SimGCD` nó cũng chỉ là `+0.1 / +0.3 / -0.1`.
  - Trên **`Test` (22 cặp)**: dao động từ **`-0.37`** (`ImageNet-100-LT / SimGCD slow`) đến **`+1.09`** (`Cars / SimGCD slow`), **trung bình chỉ `+0.29` điểm**, chỉ **1/22** cặp đạt `>= +1.0`.
  - Trong `Verdict`: **`no clear effect` trên 6/7 tập**, `HELPS` duy nhất trên Herbarium (`+1.3` bản 50ep / `+1.5` bản 200ep), kết luận `may be called necessary = NO`.
- **Tách bạch nguyên nhân thực sự của `-neighbours`:** Phép thử `-shared` đã khép kín nghi ngờ ở Vòng 1: mức tụt khổng lồ khi bỏ `-neighbours` trên `Herbarium` (`-6.0 / -9.2`), `CUB` (`-9.4 / -9.6`), `Cars` (`-5.2 / -12.0`) và toàn bộ `Test` (`-3.3` đến `-13.4`) **không đến từ trọng số láng giềng chung**, mà đến từ **phép chia `ratio` cho bên nhỏ hơn (`Tail-Aware`)** (khi tách riêng `-ratio`, mức tụt đã là `-12.8 / -15.0` trên Herbarium, `-8.5 / -8.4` trên CUB, `-3.0 / -11.7` trên Cars, `-4.7` đến `-11.7` trên toàn bộ `Test`!).
- **Khuyến nghị xử lý trong bài báo:**
  1. **Hạ trọng số láng giềng chung (Jaccard / shared-neighbour weight) xuống đúng vị thế "chi tiết cài đặt"** (một dòng gọn khi định nghĩa trọng số cạnh `w(i,j)`), **tuyệt đối không** liệt kê là thành phần đóng góp (contribution) và **loại bỏ hoàn toàn** lập luận cũ ở Vòng 1 cho rằng common-neighbours cứu Herbarium/CUB.
  2. Giữ lại trong công thức mặc định (vì không gây hại trên `Test` [TB `+0.29`], cộng thêm `+1.3`–`+1.5` trên Herbarium BaCon, và miễn phí khi đã có danh sách láng giềng mutual-kNN), nhưng trong bảng ablation chính chỉ cần 1 dòng phụ hoặc ghi chú minh bạch là hiệu ứng riêng lẻ nhỏ (`+0.18` trên `D_U`, `+0.29` trên `Test`), đóng góp thực chất của bước ghép nằm ở `ratio to the smaller side`.

### 4.2. Về câu chữ mô tả từng thành phần trong bài báo
Để số liệu và văn bản khớp nhau 100%, không hở sườn trước phản biện và tuân thủ đúng nguyên tắc **không viết bất kỳ phần nào "cứu lớp Novel hiếm trên `D_U`"** (chỉ nói chính xác chỉ số giảm/tăng kèm số đếm):

1. **Ba thành phần trụ cột (`HELPS` trên 7/7 tập, `necessary = yes`):**
   - **Multi-Prototype (`5C` micro-prototypes thay vì `C`):**
     - *Nên viết:* Tách mỗi lớp lớn thành nhiều tâm con trước khi ghép, giúp giảm đói tâm (`starved`) trên `D_U` ở **23/28 cặp `(tập, host)`** (tới `-6.9` đến `-7.8` trên ImageNet-100-LT, `-6.5` đến `-7.6` trên Herbarium BaCon) và cải thiện `All` ở **7/7 tập chuẩn** (`+1.2` đến `+4.7` trên `D_U`; `+1.6` đến `+5.6` trên `Test`).
     - *Không viết:* Không nói "cứu lớp Novel hiếm trên `D_U`" (vì trên `CIFAR-100-LT`, `uFew` của `D_U` đôi khi không tăng dù `starved` giảm).
   - **Tail-Aware (`ratio to the smaller side`, chia liên kết cho thể tích bên nhỏ hơn):**
     - *Nên viết:* Chuẩn hóa điểm ghép theo kích thước cụm nhỏ hơn để cụm nhỏ không bị tụt hạng trước cụm lớn; làm giảm `starved` ở **23/28 cặp `D_U`** và **22/22 cặp `Test`**, tăng `New` ở **26/28 cặp `D_U`** và **22/22 cặp `Test`**, đồng thời tăng `All` ở **7/7 tập chuẩn** (đặc biệt mạnh trên tập nhiều lớp/lệch nặng như Herbarium BaCon `+12.8` ở 50ep / `+15.0` class-avg [`+19.3` image-avg] ở 200ep, CUB `+8.5 / +8.4`, Cars Test `+11.7`).
     - *Không viết:* Không phóng đại rằng nó luôn tăng `uFew` trên `D_U` mọi trường hợp (có 4 ngoại lệ trên `D_U` ở `IN100` và `C100 IR100`, trong khi trên `Test` đạt tuyệt đối `22/22` cặp).
   - **Pseudo Known/Novel (neo lớp Known `D_L` + giới hạn sức chứa `room`):**
     - *Nên viết:* Dùng ảnh có nhãn `D_L` làm mỏ neo cấm gộp chéo giữa các lớp Known và đặt trần sức chứa (`1.5 × expected + 5`) để ngăn lớp Known lớn hút tràn ảnh Novel; cải thiện `All` mạnh nhất trên **7/7 tập chuẩn** (`+4.5` đến `+17.9` trên `D_U`; `+3.2` đến `+8.8` trên `Test`).
2. **Tách riêng vai trò của `room of the anchors alone` (`necessary = yes` trên các tập lệch cao):**
   - *Nên viết:* Giới hạn sức chứa mỏ neo giúp cắt mạnh lỗi hút nhầm Novel vào Known (`N->K` giảm ở **26/28 cặp `D_U`**, tới `-15.5` điểm trên `CIFAR-100-LT BaCon slow` và `-10.4` trên `ImageNet-100-LT SimGCD slow`), mang lại `HELPS` rõ rệt trên **4/4 tập lệch cao** (`+2.5` đến `+5.4` trên `D_U`, `+1.4` đến `+2.6` trên `Test`) và trung tính/nhẹ trên 3 tập fine-grained IR 10 (`+0.6` đến `+1.0` trên `D_U`, `+1.0` đến `+2.3` trên `Test`). Ghi nhận trung thực đánh đổi: trên `D_U`, đặt trần sức chứa neo Known làm `uFew` giảm nhẹ ở **24/28 cặp**, đổi lại cứu mạnh `Old` và `Few` (và trên `Test` lại tăng `All` ở cả 22/22 cặp).
3. **Đóng khung lại 2 biến thể kỹ thuật (`necessary = NO`):**
   - **`share of common neighbours (-shared)`:** Chi tiết cài đặt (hiệu ứng trung bình `+0.18` trên `D_U`, `+0.29` trên `Test`; chỉ `+1.3`–`+1.5` trên Herbarium BaCon).
   - **`links instead of centres (-neighbours)`:** Lưu ý rõ trong chú thích bảng rằng phép bỏ này gỡ đồng thời trọng số láng giềng chung **và** phép chia `ratio` (chỉ giữ mặt nạ cạnh mutual-kNN); khi giữ lại `ratio` (`-shared`) thì gần như toàn bộ mức tụt biến mất, qua đó khẳng định **chính `ratio` (`Tail-Aware`), chứ không phải trọng số láng giềng chung**, là động lực chính của bước ghép trên đồ thị.
