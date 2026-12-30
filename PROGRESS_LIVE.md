# Tiến độ chạy qua đêm — MNG Validation Campaign (`NCD_GCD (2).docx`)
- **Cập nhật lần cuối:** `2026-12-31 01:22:16` (GMT+7)
- **Tổng tiến độ Modal:** **1/31** lượt đã xong

## 1. Số dư & trạng thái các tài khoản Modal
| Profile | Đã tiêu | Còn lại ($30) | Active apps | Cảnh báo |
|---|---:|---:|---|---|
| `aloalo01` | $8.57 | **$21.43** | — |  |
| `cyclegan` | $26.52 | **$3.48** | mng-e6b-tr…(2t) | 🟡 Watch |
| `hieuphanle04-one` | $18.71 | **$11.29** | mng-rlcd-i…(1t) |  |
| `nguyentranminhtam04` | $12.77 | **$17.23** | mng-e6b-tr…(2t) |  |
| `tam01` | $20.48 | **$9.52** | mng-e6b-tr…(2t) |  |
| `tam03` | $19.05 | **$10.95** | mng-rlcd-i…(1t) |  |
| `tam05` | $18.58 | **$11.42** | mng-rlcd-i…(1t) |  |
| `wsthreeplh10` | $25.54 | **$4.46** | mng-e6b-tr…(2t) |  |

## 2. Chi tiết từng batch đang chạy trên Modal

### `tam05` (`rlcd-outputs`) — 0/1 xong
- `rlcd_herb_s0_200ep_dinov2`: [EP 150/200] loss=2.1179 ce=0.5360 lr=0.01473 (172.9s) (ckpt✓)

### `hieuphanle04-one` (`rlcd-outputs`) — 0/1 xong
- `rlcd_herb_s1_200ep_dinov2`: [EP 155/200] loss=2.1181 ce=0.5369 lr=0.01207 (172.6s) (ckpt✓)

### `tam03` (`rlcd-outputs`) — 0/1 xong
- `rlcd_herb_s2_200ep_dinov2`: [EP 155/200] loss=2.1274 ce=0.5376 lr=0.01207 (172.0s) (ckpt✓)

### `aloalo01` (`rlcd-outputs`) — 0/3 xong
- `rlcd_in100_s0_200ep_dino1_dlr`: [EP 066/200] loss=2.1709 ce=0.1611 lr=0.00757 (45.8s) (ckpt✓)
- `rlcd_in100_s1_200ep_dino1_dlr`: [EP 066/200] loss=2.1095 ce=0.1488 lr=0.00757 (45.4s) (ckpt✓)
- `rlcd_in100_s2_200ep_dino1_dlr`: [EP 060/200] loss=2.1253 ce=0.1559 lr=0.00796 (47.7s) (ckpt✓)

### `aloalo01` (`e6b-traj-outputs`) — 1/6 xong
- `e6b_cars_s0_bacon`: **DONE**
- `e6b_cars_s0_simgcd`: ep 050/100 | loss=3.858 (cls=0.112 clu=0.884 srd=0.000 pe=0.000) | 1 (ckpt✓)
- `e6b_cars_s1_bacon`: queued
- `e6b_cars_s1_simgcd`: queued
- `e6b_cars_s2_bacon`: queued
- `e6b_cars_s2_simgcd`: queued

### `tam01` (`e6b-traj-outputs`) — 0/4 xong
- `e6b_in100_s0_bacon`: ep 040/100 | loss=3.816 (ce=0.303 cl=3.513 srd=0.000 pe=0.000) | 74. (ckpt✓)
- `e6b_in100_s0_simgcd`: queued
- `e6b_in100_s1_bacon`: queued
- `e6b_in100_s1_simgcd`: queued

### `cyclegan` (`e6b-traj-outputs`) — 0/2 xong
- `e6b_in100_s2_simgcd`: ep 050/100 | loss=3.894 (cls=0.056 clu=0.606 srd=0.000 pe=0.000) | 5 (ckpt✓)
- `e6b_in100_s2_bacon`: queued

### `wsthreeplh10` (`e6b-traj-outputs`) — 0/3 xong
- `e6b_herb_s0_simgcd`: ep 010/050 | loss=4.790 (cls=0.772 clu=1.985 srd=0.000 pe=0.000) | 1 (ckpt✓)
- `e6b_cub_s0_simgcd`: queued
- `e6b_cub_s0_bacon`: queued

### `nguyentranminhtam04` (`e6b-traj-outputs`) — 0/10 xong
- `e6b_c100_s0_bacon`: ep 050/100 | loss=3.743 (ce=0.270 cl=3.473 srd=0.000 pe=0.000) | 59. (ckpt✓)
- `e6b_c100_s0_simgcd`: queued
- `e6b_c100_s1_bacon`: queued
- `e6b_c100_s1_simgcd`: queued
- `e6b_c100_s2_bacon`: queued
- `e6b_c100_s2_simgcd`: queued
- `e6b_cub_s1_bacon`: queued
- `e6b_cub_s1_simgcd`: queued
- `e6b_cub_s2_bacon`: queued
- `e6b_cub_s2_simgcd`: queued

## 3. Kết quả kiểm chứng trên máy local (`mng_validation_campaign/data/`)
- `e1_uniform_effect.csv` (114.5 KB)
- `e2_graph_ablation.csv` (119.8 KB)
- `e4_candidate_edge_scores.csv` (384.1 KB)
- `e4_volume_ablation.csv` (45.4 KB)
- `e5a_anchor_isolation.csv` (43.9 KB)
- `e5b_room_sensitivity.csv` (115.0 KB)
- `e5c_stress_all_hosts.csv` (318.3 KB)
- `e6a_audit_checks.json` (3.6 KB)
- `e6a_table_f1.csv` (2.4 KB)
- `e6c_geometry_ep0_vs_final.csv` (12.5 KB)
- `merge_logs/`: 36 file nén

## 4. Cảnh báo
- Không có cảnh báo lỗi hay sắp hết tiền.
