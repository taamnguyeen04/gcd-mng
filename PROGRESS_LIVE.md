# Tiến độ chạy qua đêm — MNG Validation Campaign (`NCD_GCD (2).docx`)
- **Cập nhật lần cuối:** `2026-12-31 04:22:19` (GMT+7)
- **Tổng tiến độ Modal:** **18/32** lượt đã xong

## 1. Số dư & trạng thái các tài khoản Modal
| Profile | Đã tiêu | Còn lại ($30) | Active apps | Cảnh báo |
|---|---:|---:|---|---|
| `aloalo01` | $19.71 | **$10.29** | mng-e6b-tr…(2t), mng-e6b-re…(1t) |  |
| `cyclegan` | $27.73 | **$2.27** | — |  |
| `hieuphanle04-one` | $20.97 | **$9.03** | — |  |
| `nguyentranminhtam04` | $15.96 | **$14.04** | mng-e6b-tr…(2t) |  |
| `tam01` | $23.70 | **$6.30** | mng-e6b-tr…(2t) |  |
| `tam03` | $21.28 | **$8.72** | — |  |
| `tam05` | $21.55 | **$8.45** | mng-e6b-tr…(2t) |  |
| `wsthreeplh10` | $28.44 | **$1.56** | — |  |

## 2. Chi tiết từng batch đang chạy trên Modal

### `tam05` (`rlcd-outputs`) — 1/1 xong
- `rlcd_herb_s0_200ep_dinov2`: **DONE**

### `tam05` (`e6b-traj-outputs`) — 0/1 xong
- `e6b_herb_s0_bacon`: ep 005/050 | loss=5.133 (ce=1.539 cl=3.594 srd=0.000 pe=0.000) | 210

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
- `e6b_cars_s2_simgcd`: ep 080/100 | loss=3.837 (cls=0.099 clu=0.842 srd=0.000 pe=0.000) | 2 (ckpt✓)
- `e6b_in100_s2_bacon`: ep 090/100 | loss=3.811 (ce=0.297 cl=3.514 srd=0.000 pe=0.000) | 76. (ckpt✓)

### `tam01` (`e6b-traj-outputs`) — 1/4 xong
- `e6b_in100_s0_bacon`: **DONE**
- `e6b_in100_s0_simgcd`: ep 090/100 | loss=3.869 (cls=0.041 clu=0.579 srd=0.000 pe=0.000) | 5 (ckpt✓)
- `e6b_in100_s1_bacon`: queued
- `e6b_in100_s1_simgcd`: queued

### `cyclegan` (`e6b-traj-outputs`) — 1/1 xong
- `e6b_in100_s2_simgcd`: **DONE**

### `wsthreeplh10` (`e6b-traj-outputs`) — 3/3 xong
- `e6b_herb_s0_simgcd`: **DONE**
- `e6b_cub_s0_simgcd`: **DONE**
- `e6b_cub_s0_bacon`: **DONE**

### `nguyentranminhtam04` (`e6b-traj-outputs`) — 2/10 xong
- `e6b_c100_s0_bacon`: **DONE**
- `e6b_c100_s0_simgcd`: **DONE**
- `e6b_c100_s1_bacon`: ep 040/100 | loss=3.797 (ce=0.289 cl=3.508 srd=0.000 pe=0.000) | 59. (ckpt✓)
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
- Không có cảnh báo lỗi hay sắp hết tiền.
