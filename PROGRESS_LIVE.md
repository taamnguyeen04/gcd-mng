# Tiến độ chạy qua đêm — MNG Validation Campaign (`NCD_GCD (2).docx`)
- **Cập nhật lần cuối:** `2026-12-31 01:52:16` (GMT+7)
- **Tổng tiến độ Modal:** **2/31** lượt đã xong

## 1. Số dư & trạng thái các tài khoản Modal
| Profile | Đã tiêu | Còn lại ($30) | Active apps | Cảnh báo |
|---|---:|---:|---|---|
| `aloalo01` | $10.74 | **$19.26** | mng-e6b-tr…(2t), mng-rlcd-i…(3t) |  |
| `cyclegan` | $27.06 | **$2.94** | mng-e6b-tr…(2t) | 🟡 Watch |
| `hieuphanle04-one` | $19.24 | **$10.76** | mng-rlcd-i…(1t) |  |
| `nguyentranminhtam04` | $13.30 | **$16.70** | mng-e6b-tr…(2t) |  |
| `tam01` | $21.01 | **$8.99** | mng-e6b-tr…(2t) |  |
| `tam03` | $19.58 | **$10.42** | mng-rlcd-i…(1t) |  |
| `tam05` | $19.11 | **$10.89** | mng-rlcd-i…(1t) |  |
| `wsthreeplh10` | $26.07 | **$3.93** | mng-e6b-tr…(2t) | 🟡 Watch |

## 2. Chi tiết từng batch đang chạy trên Modal

### `tam05` (`rlcd-outputs`) — 0/1 xong
- `rlcd_herb_s0_200ep_dinov2`: [EP 160/200] loss=2.0894 ce=0.5366 lr=0.00964 (173.2s) (ckpt✓)

### `hieuphanle04-one` (`rlcd-outputs`) — 0/1 xong
- `rlcd_herb_s1_200ep_dinov2`: [EP 165/200] loss=2.0874 ce=0.5369 lr=0.00746 (175.0s) (ckpt✓)

### `tam03` (`rlcd-outputs`) — 0/1 xong
- `rlcd_herb_s2_200ep_dinov2`: [EP 165/200] loss=2.0932 ce=0.5359 lr=0.00746 (172.0s) (ckpt✓)

### `aloalo01` (`rlcd-outputs`) — 0/3 xong
- `rlcd_in100_s0_200ep_dino1_dlr`: [EP 105/200] loss=2.0801 ce=0.1358 lr=0.00466 (46.1s) (ckpt✓)
- `rlcd_in100_s1_200ep_dino1_dlr`: [EP 105/200] loss=2.0759 ce=0.1280 lr=0.00466 (45.3s) (ckpt✓)
- `rlcd_in100_s2_200ep_dino1_dlr`: [EP 097/200] loss=2.1141 ce=0.1361 lr=0.00528 (47.7s) (ckpt✓)

### `aloalo01` (`e6b-traj-outputs`) — 2/6 xong
- `e6b_cars_s0_bacon`: **DONE**
- `e6b_cars_s0_simgcd`: **DONE**
- `e6b_cars_s1_bacon`: ep 020/100 | loss=4.166 (ce=0.659 cl=3.507 srd=0.000 pe=0.000) | 20. (ckpt✓)
- `e6b_cars_s1_simgcd`: queued
- `e6b_cars_s2_bacon`: queued
- `e6b_cars_s2_simgcd`: queued

### `tam01` (`e6b-traj-outputs`) — 0/4 xong
- `e6b_in100_s0_bacon`: ep 060/100 | loss=3.813 (ce=0.301 cl=3.512 srd=0.000 pe=0.000) | 73. (ckpt✓)
- `e6b_in100_s0_simgcd`: queued
- `e6b_in100_s1_bacon`: queued
- `e6b_in100_s1_simgcd`: queued

### `cyclegan` (`e6b-traj-outputs`) — 0/2 xong
- `e6b_in100_s2_simgcd`: ep 080/100 | loss=3.858 (cls=0.041 clu=0.573 srd=0.000 pe=0.000) | 5 (ckpt✓)
- `e6b_in100_s2_bacon`: queued

### `wsthreeplh10` (`e6b-traj-outputs`) — 0/3 xong
- `e6b_herb_s0_simgcd`: ep 020/050 | loss=4.380 (cls=0.456 clu=1.620 srd=0.000 pe=0.000) | 1 (ckpt✓)
- `e6b_cub_s0_simgcd`: queued
- `e6b_cub_s0_bacon`: queued

### `nguyentranminhtam04` (`e6b-traj-outputs`) — 0/10 xong
- `e6b_c100_s0_bacon`: ep 080/100 | loss=3.747 (ce=0.267 cl=3.480 srd=0.000 pe=0.000) | 59. (ckpt✓)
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
