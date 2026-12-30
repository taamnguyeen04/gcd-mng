# Tiến độ chạy qua đêm — MNG Validation Campaign (`NCD_GCD (2).docx`)
- **Cập nhật lần cuối:** `2026-12-31 03:22:16` (GMT+7)
- **Tổng tiến độ Modal:** **11/31** lượt đã xong

## 1. Số dư & trạng thái các tài khoản Modal
| Profile | Đã tiêu | Còn lại ($30) | Active apps | Cảnh báo |
|---|---:|---:|---|---|
| `aloalo01` | $17.56 | **$12.44** | mng-e6b-tr…(2t), mng-e6b-re…(1t) |  |
| `cyclegan` | $27.73 | **$2.27** | — |  |
| `hieuphanle04-one` | $20.82 | **$9.18** | mng-rlcd-i…(1t) |  |
| `nguyentranminhtam04` | $14.89 | **$15.11** | mng-e6b-tr…(2t) |  |
| `tam01` | $22.63 | **$7.37** | mng-e6b-tr…(2t) |  |
| `tam03` | $21.16 | **$8.84** | mng-rlcd-i…(1t) |  |
| `tam05` | $20.70 | **$9.30** | mng-rlcd-i…(1t) |  |
| `wsthreeplh10` | $27.67 | **$2.33** | mng-e6b-tr…(2t) | 🔴 LOW CREDIT |

## 2. Chi tiết từng batch đang chạy trên Modal

### `tam05` (`rlcd-outputs`) — 0/1 xong
- `rlcd_herb_s0_200ep_dinov2`: [EP 190/200] loss=2.0592 ce=0.5340 lr=0.00071 (172.4s) (ckpt✓)

### `hieuphanle04-one` (`rlcd-outputs`) — 0/1 xong
- `rlcd_herb_s1_200ep_dinov2`: [EP 195/200] loss=2.0705 ce=0.5353 lr=0.00025 (172.9s) (ckpt✓)

### `tam03` (`rlcd-outputs`) — 0/1 xong
- `rlcd_herb_s2_200ep_dinov2`: [EP 195/200] loss=2.0625 ce=0.5356 lr=0.00025 (171.9s) (ckpt✓)

### `aloalo01` (`rlcd-outputs`) — 3/3 xong
- `rlcd_in100_s0_200ep_dino1_dlr`: **DONE**
- `rlcd_in100_s1_200ep_dino1_dlr`: **DONE**
- `rlcd_in100_s2_200ep_dino1_dlr`: **DONE**

### `aloalo01` (`e6b-traj-outputs`) — 4/7 xong
- `e6b_cars_s0_bacon`: **DONE**
- `e6b_cars_s0_simgcd`: **DONE**
- `e6b_cars_s1_bacon`: **DONE**
- `e6b_cars_s1_simgcd`: **DONE**
- `e6b_cars_s2_bacon`: ep 020/100 | loss=4.103 (ce=0.624 cl=3.480 srd=0.000 pe=0.000) | 20. (ckpt✓)
- `e6b_cars_s2_simgcd`: queued
- `e6b_in100_s2_bacon`: ep 040/100 | loss=3.858 (ce=0.313 cl=3.545 srd=0.000 pe=0.000) | 75. (ckpt✓)

### `tam01` (`e6b-traj-outputs`) — 1/4 xong
- `e6b_in100_s0_bacon`: **DONE**
- `e6b_in100_s0_simgcd`: ep 030/100 | loss=3.918 (cls=0.072 clu=0.648 srd=0.000 pe=0.000) | 5 (ckpt✓)
- `e6b_in100_s1_bacon`: queued
- `e6b_in100_s1_simgcd`: queued

### `cyclegan` (`e6b-traj-outputs`) — 1/1 xong
- `e6b_in100_s2_simgcd`: **DONE**

### `wsthreeplh10` (`e6b-traj-outputs`) — 1/3 xong
- `e6b_herb_s0_simgcd`: **DONE**
- `e6b_cub_s0_simgcd`: ep 060/100 | loss=4.076 (cls=0.243 clu=1.193 srd=0.000 pe=0.000) | 1 (ckpt✓)
- `e6b_cub_s0_bacon`: queued

### `nguyentranminhtam04` (`e6b-traj-outputs`) — 1/10 xong
- `e6b_c100_s0_bacon`: **DONE**
- `e6b_c100_s0_simgcd`: ep 080/100 | loss=4.331 (cls=0.355 clu=1.216 srd=0.000 pe=0.000) | 4 (ckpt✓)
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
- LOW_CREDIT wsthreeplh10: $2.33 left while running ['mng-e6b-tr…(2t)']
