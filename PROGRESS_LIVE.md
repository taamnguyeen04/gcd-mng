# Tiến độ chạy qua đêm — MNG Validation Campaign (`NCD_GCD (2).docx`)
- **Cập nhật lần cuối:** `2026-12-31 03:52:17` (GMT+7)
- **Tổng tiến độ Modal:** **17/31** lượt đã xong

## 1. Số dư & trạng thái các tài khoản Modal
| Profile | Đã tiêu | Còn lại ($30) | Active apps | Cảnh báo |
|---|---:|---:|---|---|
| `aloalo01` | $18.61 | **$11.39** | mng-e6b-tr…(2t), mng-e6b-re…(1t) |  |
| `cyclegan` | $27.73 | **$2.27** | — |  |
| `hieuphanle04-one` | $20.97 | **$9.03** | — |  |
| `nguyentranminhtam04` | $15.41 | **$14.59** | mng-e6b-tr…(2t) |  |
| `tam01` | $23.15 | **$6.85** | mng-e6b-tr…(2t) |  |
| `tam03` | $21.28 | **$8.72** | — |  |
| `tam05` | $21.06 | **$8.94** | — |  |
| `wsthreeplh10` | $28.19 | **$1.81** | mng-e6b-tr…(2t) | 🔴 LOW CREDIT |

## 2. Chi tiết từng batch đang chạy trên Modal

### `tam05` (`rlcd-outputs`) — 1/1 xong
- `rlcd_herb_s0_200ep_dinov2`: **DONE**

### `hieuphanle04-one` (`rlcd-outputs`) — 1/1 xong
- `rlcd_herb_s1_200ep_dinov2`: **DONE**

### `tam03` (`rlcd-outputs`) — 1/1 xong
- `rlcd_herb_s2_200ep_dinov2`: **DONE**

### `aloalo01` (`rlcd-outputs`) — 3/3 xong
- `rlcd_in100_s0_200ep_dino1_dlr`: **DONE**
- `rlcd_in100_s1_200ep_dino1_dlr`: **DONE**
- `rlcd_in100_s2_200ep_dino1_dlr`: **DONE**

### `aloalo01` (`e6b-traj-outputs`) — 5/7 xong
- `e6b_cars_s0_bacon`: **DONE**
- `e6b_cars_s0_simgcd`: **DONE**
- `e6b_cars_s1_bacon`: **DONE**
- `e6b_cars_s1_simgcd`: **DONE**
- `e6b_cars_s2_bacon`: **DONE**
- `e6b_cars_s2_simgcd`: queued
- `e6b_in100_s2_bacon`: ep 060/100 | loss=3.826 (ce=0.301 cl=3.525 srd=0.000 pe=0.000) | 75. (ckpt✓)

### `tam01` (`e6b-traj-outputs`) — 1/4 xong
- `e6b_in100_s0_bacon`: **DONE**
- `e6b_in100_s0_simgcd`: ep 060/100 | loss=3.858 (cls=0.049 clu=0.589 srd=0.000 pe=0.000) | 5 (ckpt✓)
- `e6b_in100_s1_bacon`: queued
- `e6b_in100_s1_simgcd`: queued

### `cyclegan` (`e6b-traj-outputs`) — 1/1 xong
- `e6b_in100_s2_simgcd`: **DONE**

### `wsthreeplh10` (`e6b-traj-outputs`) — 2/3 xong
- `e6b_herb_s0_simgcd`: **DONE**
- `e6b_cub_s0_simgcd`: **DONE**
- `e6b_cub_s0_bacon`: ep 050/100 | loss=3.849 (ce=0.491 cl=3.358 srd=0.000 pe=0.000) | 15. (ckpt✓)

### `nguyentranminhtam04` (`e6b-traj-outputs`) — 2/10 xong
- `e6b_c100_s0_bacon`: **DONE**
- `e6b_c100_s0_simgcd`: **DONE**
- `e6b_c100_s1_bacon`: ep 010/100 | loss=4.004 (ce=0.437 cl=3.567 srd=0.000 pe=0.000) | 59. (ckpt✓)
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
- `e3_controlled_ir_sweep.csv` (240.4 KB)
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
- LOW_CREDIT wsthreeplh10: $1.81 left while running ['mng-e6b-tr…(2t)']
