# Tiến độ chạy qua đêm — MNG Validation Campaign (`NCD_GCD (2).docx`)
- **Cập nhật lần cuối:** `2026-12-31 05:52:16` (GMT+7)
- **Tổng tiến độ Modal:** **22/32** lượt đã xong

## 1. Số dư & trạng thái các tài khoản Modal
| Profile | Đã tiêu | Còn lại ($30) | Active apps | Cảnh báo |
|---|---:|---:|---|---|
| `aloalo01` | $20.10 | **$9.90** | — |  |
| `cyclegan` | $27.73 | **$2.27** | — |  |
| `hieuphanle04-one` | $20.97 | **$9.03** | — |  |
| `nguyentranminhtam04` | $17.55 | **$12.45** | mng-e6b-tr…(2t) |  |
| `tam01` | $25.30 | **$4.70** | mng-e6b-tr…(2t) |  |
| `tam03` | $21.28 | **$8.72** | — |  |
| `tam05` | $23.14 | **$6.86** | mng-e6b-tr…(2t) |  |
| `wsthreeplh10` | $28.44 | **$1.56** | — |  |

## 2. Chi tiết từng batch đang chạy trên Modal

### `tam05` (`rlcd-outputs`) — 1/1 xong
- `rlcd_herb_s0_200ep_dinov2`: **DONE**

### `tam05` (`e6b-traj-outputs`) — 0/1 xong
- `e6b_herb_s0_bacon`: ep 020/050 | loss=4.403 (ce=0.990 cl=3.414 srd=0.000 pe=0.000) | 210 (ckpt✓)

### `hieuphanle04-one` (`rlcd-outputs`) — 1/1 xong
- `rlcd_herb_s1_200ep_dinov2`: **DONE**

### `tam03` (`rlcd-outputs`) — 1/1 xong
- `rlcd_herb_s2_200ep_dinov2`: **DONE**

### `aloalo01` (`rlcd-outputs`) — 3/3 xong
- `rlcd_in100_s0_200ep_dino1_dlr`: **DONE**
- `rlcd_in100_s1_200ep_dino1_dlr`: **DONE**
- `rlcd_in100_s2_200ep_dino1_dlr`: **DONE**

### `aloalo01` (`e6b-traj-outputs`) — 7/7 xong
- `e6b_cars_s0_bacon`: **DONE**
- `e6b_cars_s0_simgcd`: **DONE**
- `e6b_cars_s1_bacon`: **DONE**
- `e6b_cars_s1_simgcd`: **DONE**
- `e6b_cars_s2_bacon`: **DONE**
- `e6b_cars_s2_simgcd`: **DONE**
- `e6b_in100_s2_bacon`: **DONE**

### `tam01` (`e6b-traj-outputs`) — 2/4 xong
- `e6b_in100_s0_bacon`: **DONE**
- `e6b_in100_s0_simgcd`: **DONE**
- `e6b_in100_s1_bacon`: ep 060/100 | loss=3.848 (ce=0.306 cl=3.543 srd=0.000 pe=0.000) | 75. (ckpt✓)
- `e6b_in100_s1_simgcd`: queued

### `cyclegan` (`e6b-traj-outputs`) — 1/1 xong
- `e6b_in100_s2_simgcd`: **DONE**

### `wsthreeplh10` (`e6b-traj-outputs`) — 3/3 xong
- `e6b_herb_s0_simgcd`: **DONE**
- `e6b_cub_s0_simgcd`: **DONE**
- `e6b_cub_s0_bacon`: **DONE**

### `nguyentranminhtam04` (`e6b-traj-outputs`) — 3/10 xong
- `e6b_c100_s0_bacon`: **DONE**
- `e6b_c100_s0_simgcd`: **DONE**
- `e6b_c100_s1_bacon`: **DONE**
- `e6b_c100_s1_simgcd`: ep 030/100 | loss=4.492 (cls=0.442 clu=1.401 srd=0.000 pe=0.000) | 4 (ckpt✓)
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
- `e6b_trajectory_scores.csv` (24.5 KB)
- `e6c_geometry_ep0_vs_final.csv` (12.5 KB)
- `merge_logs/`: 36 file nén

## 4. Cảnh báo
- Không có cảnh báo lỗi hay sắp hết tiền.
