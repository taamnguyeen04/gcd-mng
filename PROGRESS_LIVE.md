# Tiến độ chạy qua đêm — MNG Validation Campaign (`NCD_GCD (2).docx`)
- **Cập nhật lần cuối:** `2026-12-31 00:33:29` (GMT+7)
- **Tổng tiến độ Modal:** **0/31** lượt đã xong

## 1. Số dư & trạng thái các tài khoản Modal
| Profile | Đã tiêu | Còn lại ($30) | Active apps | Cảnh báo |
|---|---:|---:|---|---|
| `aloalo01` | $5.05 | **$24.95** | mng-e6b-tr…(2t), mng-rlcd-i…(3t) |  |
| `cyclegan` | $25.65 | **$4.35** | mng-e6b-tr…(2t) |  |
| `hieuphanle04-one` | $17.85 | **$12.15** | mng-rlcd-i…(1t) |  |
| `nguyentranminhtam04` | $11.90 | **$18.10** | mng-e6b-tr…(2t) |  |
| `tam01` | $19.54 | **$10.46** | mng-e6b-tr…(2t) |  |
| `tam03` | $18.19 | **$11.81** | mng-rlcd-i…(1t) |  |
| `tam05` | $17.72 | **$12.28** | mng-rlcd-i…(1t) |  |
| `wsthreeplh10` | $24.67 | **$5.33** | mng-e6b-tr…(2t) |  |

## 2. Chi tiết từng batch đang chạy trên Modal

### `tam05` (`rlcd-outputs`) — 0/1 xong
- `rlcd_herb_s0_200ep_dinov2`: [EP 135/200] loss=2.1709 ce=0.5347 lr=0.02395 (172.8s) (ckpt✓)

### `hieuphanle04-one` (`rlcd-outputs`) — 0/1 xong
- `rlcd_herb_s1_200ep_dinov2`: [EP 135/200] loss=2.2136 ce=0.5428 lr=0.02395 (173.4s) (ckpt✓)

### `tam03` (`rlcd-outputs`) — 0/1 xong
- `rlcd_herb_s2_200ep_dinov2`: [EP 135/200] loss=2.2073 ce=0.5363 lr=0.02395 (172.0s) (ckpt✓)

### `aloalo01` (`rlcd-outputs`) — 0/3 xong
- `rlcd_in100_s0_200ep_dino1_dlr`: [EP 001/200] loss=5.2155 ce=0.8706 lr=0.01000 (47.6s)
- `rlcd_in100_s1_200ep_dino1_dlr`: [EP 002/200] loss=3.5035 ce=0.3661 lr=0.01000 (46.4s)
- `rlcd_in100_s2_200ep_dino1_dlr`: [EP 001/200] loss=5.2113 ce=0.8593 lr=0.01000 (47.0s)

### `aloalo01` (`e6b-traj-outputs`) — 0/6 xong
- `e6b_cars_s0_bacon`: ep 030/100 | loss=4.013 (ce=0.577 cl=3.436 srd=0.000 pe=0.000) | 20. (ckpt✓)
- `e6b_cars_s0_simgcd`: queued
- `e6b_cars_s1_bacon`: queued
- `e6b_cars_s1_simgcd`: queued
- `e6b_cars_s2_bacon`: queued
- `e6b_cars_s2_simgcd`: queued

### `tam01` (`e6b-traj-outputs`) — 0/4 xong
- `e6b_in100_s0_bacon`: ep 010/100 | loss=4.014 (ce=0.440 cl=3.574 srd=0.000 pe=0.000) | 74. (ckpt✓)
- `e6b_in100_s0_simgcd`: queued
- `e6b_in100_s1_bacon`: queued
- `e6b_in100_s1_simgcd`: queued

### `cyclegan` (`e6b-traj-outputs`) — 0/2 xong
- `e6b_in100_s2_simgcd`: ep 010/100 | loss=4.086 (cls=0.111 clu=0.864 srd=0.000 pe=0.000) | 5 (ckpt✓)
- `e6b_in100_s2_bacon`: queued

### `wsthreeplh10` (`e6b-traj-outputs`) — 0/3 xong
- `e6b_herb_s0_simgcd`: ep 001/050 | loss=7.742 (cls=3.318 clu=4.360 srd=0.000 pe=0.000) | 1
- `e6b_cub_s0_simgcd`: queued
- `e6b_cub_s0_bacon`: queued

### `nguyentranminhtam04` (`e6b-traj-outputs`) — 0/10 xong
- `e6b_c100_s0_bacon`: ep 010/100 | loss=4.048 (ce=0.449 cl=3.598 srd=0.000 pe=0.000) | 59. (ckpt✓)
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
- `merge_logs/`: 36 file nén

## 4. Cảnh báo
- Không có cảnh báo lỗi hay sắp hết tiền.
