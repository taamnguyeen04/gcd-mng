# Tiến độ chạy qua đêm — MNG Validation Campaign (`NCD_GCD (2).docx`)
- **Cập nhật lần cuối:** `2026-12-31 00:52:17` (GMT+7)
- **Tổng tiến độ Modal:** **0/31** lượt đã xong

## 1. Số dư & trạng thái các tài khoản Modal
| Profile | Đã tiêu | Còn lại ($30) | Active apps | Cảnh báo |
|---|---:|---:|---|---|
| `aloalo01` | $6.42 | **$23.58** | mng-e6b-tr…(2t), mng-rlcd-i…(3t) |  |
| `cyclegan` | $25.99 | **$4.01** | mng-e6b-tr…(2t) |  |
| `hieuphanle04-one` | $18.18 | **$11.82** | mng-rlcd-i…(1t) |  |
| `nguyentranminhtam04` | $12.23 | **$17.77** | mng-e6b-tr…(2t) |  |
| `tam01` | $19.88 | **$10.12** | mng-e6b-tr…(2t) |  |
| `tam03` | $18.52 | **$11.48** | mng-rlcd-i…(1t) |  |
| `tam05` | $18.05 | **$11.95** | mng-rlcd-i…(1t) |  |
| `wsthreeplh10` | $25.01 | **$4.99** | mng-e6b-tr…(2t) |  |

## 2. Chi tiết từng batch đang chạy trên Modal

### `tam05` (`rlcd-outputs`) — 0/1 xong
- `rlcd_herb_s0_200ep_dinov2`: [EP 140/200] loss=2.1634 ce=0.5362 lr=0.02069 (173.1s) (ckpt✓)

### `hieuphanle04-one` (`rlcd-outputs`) — 0/1 xong
- `rlcd_herb_s1_200ep_dinov2`: [EP 145/200] loss=2.1691 ce=0.5409 lr=0.01761 (172.9s) (ckpt✓)

### `tam03` (`rlcd-outputs`) — 0/1 xong
- `rlcd_herb_s2_200ep_dinov2`: [EP 145/200] loss=2.1844 ce=0.5382 lr=0.01761 (172.4s) (ckpt✓)

### `aloalo01` (`rlcd-outputs`) — 0/3 xong
- `rlcd_in100_s0_200ep_dino1_dlr`: [EP 026/200] loss=2.2587 ce=0.1985 lr=0.00959 (45.8s) (ckpt✓)
- `rlcd_in100_s1_200ep_dino1_dlr`: [EP 027/200] loss=2.2484 ce=0.1921 lr=0.00956 (45.2s) (ckpt✓)
- `rlcd_in100_s2_200ep_dino1_dlr`: [EP 025/200] loss=2.2777 ce=0.2004 lr=0.00962 (48.0s) (ckpt✓)

### `aloalo01` (`e6b-traj-outputs`) — 0/6 xong
- `e6b_cars_s0_bacon`: ep 070/100 | loss=3.949 (ce=0.540 cl=3.409 srd=0.000 pe=0.000) | 21. (ckpt✓)
- `e6b_cars_s0_simgcd`: queued
- `e6b_cars_s1_bacon`: queued
- `e6b_cars_s1_simgcd`: queued
- `e6b_cars_s2_bacon`: queued
- `e6b_cars_s2_simgcd`: queued

### `tam01` (`e6b-traj-outputs`) — 0/4 xong
- `e6b_in100_s0_bacon`: ep 020/100 | loss=3.927 (ce=0.371 cl=3.556 srd=0.000 pe=0.000) | 74. (ckpt✓)
- `e6b_in100_s0_simgcd`: queued
- `e6b_in100_s1_bacon`: queued
- `e6b_in100_s1_simgcd`: queued

### `cyclegan` (`e6b-traj-outputs`) — 0/2 xong
- `e6b_in100_s2_simgcd`: ep 020/100 | loss=3.951 (cls=0.085 clu=0.702 srd=0.000 pe=0.000) | 5 (ckpt✓)
- `e6b_in100_s2_bacon`: queued

### `wsthreeplh10` (`e6b-traj-outputs`) — 0/3 xong
- `e6b_herb_s0_simgcd`: ep 005/050 | loss=5.400 (cls=1.212 clu=2.553 srd=0.000 pe=0.000) | 1 (ckpt✓)
- `e6b_cub_s0_simgcd`: queued
- `e6b_cub_s0_bacon`: queued

### `nguyentranminhtam04` (`e6b-traj-outputs`) — 0/10 xong
- `e6b_c100_s0_bacon`: ep 030/100 | loss=3.830 (ce=0.306 cl=3.524 srd=0.000 pe=0.000) | 59. (ckpt✓)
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
