# Tiến độ chạy qua đêm — MNG Validation Campaign (`NCD_GCD (2).docx`)
- **Cập nhật lần cuối:** `2026-12-31 02:22:16` (GMT+7)
- **Tổng tiến độ Modal:** **4/31** lượt đã xong

## 1. Số dư & trạng thái các tài khoản Modal
| Profile | Đã tiêu | Còn lại ($30) | Active apps | Cảnh báo |
|---|---:|---:|---|---|
| `aloalo01` | $12.90 | **$17.10** | mng-e6b-tr…(2t), mng-rlcd-i…(3t) |  |
| `cyclegan` | $27.59 | **$2.41** | mng-e6b-tr…(2t) | 🔴 LOW CREDIT |
| `hieuphanle04-one` | $19.77 | **$10.23** | mng-rlcd-i…(1t) |  |
| `nguyentranminhtam04` | $13.83 | **$16.17** | mng-e6b-tr…(2t) |  |
| `tam01` | $21.58 | **$8.42** | mng-e6b-tr…(2t) |  |
| `tam03` | $20.11 | **$9.89** | mng-rlcd-i…(1t) |  |
| `tam05` | $19.64 | **$10.36** | mng-rlcd-i…(1t) |  |
| `wsthreeplh10` | $26.60 | **$3.40** | mng-e6b-tr…(2t) | 🟡 Watch |

## 2. Chi tiết từng batch đang chạy trên Modal

### `tam05` (`rlcd-outputs`) — 0/1 xong
- `rlcd_herb_s0_200ep_dinov2`: [EP 170/200] loss=2.0868 ce=0.5340 lr=0.00554 (172.9s) (ckpt✓)

### `hieuphanle04-one` (`rlcd-outputs`) — 0/1 xong
- `rlcd_herb_s1_200ep_dinov2`: [EP 175/200] loss=2.0905 ce=0.5387 lr=0.00390 (172.2s) (ckpt✓)

### `tam03` (`rlcd-outputs`) — 0/1 xong
- `rlcd_herb_s2_200ep_dinov2`: [EP 175/200] loss=2.0859 ce=0.5346 lr=0.00390 (171.9s) (ckpt✓)

### `aloalo01` (`rlcd-outputs`) — 0/3 xong
- `rlcd_in100_s0_200ep_dino1_dlr`: [EP 144/200] loss=2.0557 ce=0.1209 lr=0.00189 (45.6s) (ckpt✓)
- `rlcd_in100_s1_200ep_dino1_dlr`: [EP 144/200] loss=2.0613 ce=0.1205 lr=0.00189 (45.5s) (ckpt✓)
- `rlcd_in100_s2_200ep_dino1_dlr`: [EP 135/200] loss=2.0712 ce=0.1290 lr=0.00246 (47.8s) (ckpt✓)

### `aloalo01` (`e6b-traj-outputs`) — 2/6 xong
- `e6b_cars_s0_bacon`: **DONE**
- `e6b_cars_s0_simgcd`: **DONE**
- `e6b_cars_s1_bacon`: ep 090/100 | loss=3.905 (ce=0.523 cl=3.381 srd=0.000 pe=0.000) | 21. (ckpt✓)
- `e6b_cars_s1_simgcd`: queued
- `e6b_cars_s2_bacon`: queued
- `e6b_cars_s2_simgcd`: queued

### `tam01` (`e6b-traj-outputs`) — 0/4 xong
- `e6b_in100_s0_bacon`: ep 080/100 | loss=3.804 (ce=0.294 cl=3.510 srd=0.000 pe=0.000) | 74. (ckpt✓)
- `e6b_in100_s0_simgcd`: queued
- `e6b_in100_s1_bacon`: queued
- `e6b_in100_s1_simgcd`: queued

### `cyclegan` (`e6b-traj-outputs`) — 1/2 xong
- `e6b_in100_s2_simgcd`: **DONE**
- `e6b_in100_s2_bacon`: ep 010/100 | loss=3.993 (ce=0.429 cl=3.564 srd=0.000 pe=0.000) | 75. (ckpt✓)

### `wsthreeplh10` (`e6b-traj-outputs`) — 0/3 xong
- `e6b_herb_s0_simgcd`: ep 030/050 | loss=4.247 (cls=0.356 clu=1.505 srd=0.000 pe=0.000) | 1 (ckpt✓)
- `e6b_cub_s0_simgcd`: queued
- `e6b_cub_s0_bacon`: queued

### `nguyentranminhtam04` (`e6b-traj-outputs`) — 1/10 xong
- `e6b_c100_s0_bacon`: **DONE**
- `e6b_c100_s0_simgcd`: ep 010/100 | loss=4.742 (cls=0.614 clu=1.683 srd=0.000 pe=0.000) | 4 (ckpt✓)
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
- LOW_CREDIT cyclegan: $2.41 left while running ['mng-e6b-tr…(2t)']
