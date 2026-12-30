# Tiến độ chạy qua đêm — MNG Validation Campaign (`NCD_GCD (2).docx`)
- **Cập nhật lần cuối:** `2026-12-31 02:52:18` (GMT+7)
- **Tổng tiến độ Modal:** **6/31** lượt đã xong

## 1. Số dư & trạng thái các tài khoản Modal
| Profile | Đã tiêu | Còn lại ($30) | Active apps | Cảnh báo |
|---|---:|---:|---|---|
| `aloalo01` | $15.41 | **$14.59** | mng-e6b-tr…(2t), mng-rlcd-i…(3t), mng-e6b-re…(1t) |  |
| `cyclegan` | $27.73 | **$2.27** | — |  |
| `hieuphanle04-one` | $20.30 | **$9.70** | mng-rlcd-i…(1t) |  |
| `nguyentranminhtam04` | $14.36 | **$15.64** | mng-e6b-tr…(2t) |  |
| `tam01` | $22.10 | **$7.90** | mng-e6b-tr…(2t) |  |
| `tam03` | $20.63 | **$9.37** | mng-rlcd-i…(1t) |  |
| `tam05` | $20.17 | **$9.83** | mng-rlcd-i…(1t) |  |
| `wsthreeplh10` | $27.13 | **$2.87** | mng-e6b-tr…(2t) | 🟡 Watch |

## 2. Chi tiết từng batch đang chạy trên Modal

### `tam05` (`rlcd-outputs`) — 0/1 xong
- `rlcd_herb_s0_200ep_dinov2`: [EP 180/200] loss=2.0746 ce=0.5352 lr=0.00254 (172.5s) (ckpt✓)

### `hieuphanle04-one` (`rlcd-outputs`) — 0/1 xong
- `rlcd_herb_s1_200ep_dinov2`: [EP 185/200] loss=2.0682 ce=0.5363 lr=0.00148 (172.7s) (ckpt✓)

### `tam03` (`rlcd-outputs`) — 0/1 xong
- `rlcd_herb_s2_200ep_dinov2`: [EP 185/200] loss=2.0795 ce=0.5365 lr=0.00148 (172.0s) (ckpt✓)

### `aloalo01` (`rlcd-outputs`) — 0/3 xong
- `rlcd_in100_s0_200ep_dino1_dlr`: [EP 183/200] loss=2.0377 ce=0.1164 lr=0.00028 (45.7s) (ckpt✓)
- `rlcd_in100_s1_200ep_dino1_dlr`: [EP 184/200] loss=2.0573 ce=0.1173 lr=0.00026 (45.8s) (ckpt✓)
- `rlcd_in100_s2_200ep_dino1_dlr`: [EP 172/200] loss=2.0315 ce=0.1229 lr=0.00057 (47.7s) (ckpt✓)

### `aloalo01` (`e6b-traj-outputs`) — 3/7 xong
- `e6b_cars_s0_bacon`: **DONE**
- `e6b_cars_s0_simgcd`: **DONE**
- `e6b_cars_s1_bacon`: **DONE**
- `e6b_cars_s1_simgcd`: ep 070/100 | loss=3.810 (cls=0.096 clu=0.839 srd=0.000 pe=0.000) | 1 (ckpt✓)
- `e6b_cars_s2_bacon`: queued
- `e6b_cars_s2_simgcd`: queued
- `e6b_in100_s2_bacon`: ep 020/100 | loss=3.897 (ce=0.357 cl=3.540 srd=0.000 pe=0.000) | 75. (ckpt✓)

### `tam01` (`e6b-traj-outputs`) — 1/4 xong
- `e6b_in100_s0_bacon`: **DONE**
- `e6b_in100_s0_simgcd`: ep 010/100 | loss=4.072 (cls=0.105 clu=0.852 srd=0.000 pe=0.000) | 5 (ckpt✓)
- `e6b_in100_s1_bacon`: queued
- `e6b_in100_s1_simgcd`: queued

### `cyclegan` (`e6b-traj-outputs`) — 1/1 xong
- `e6b_in100_s2_simgcd`: **DONE**

### `wsthreeplh10` (`e6b-traj-outputs`) — 0/3 xong
- `e6b_herb_s0_simgcd`: ep 040/050 | loss=4.195 (cls=0.331 clu=1.448 srd=0.000 pe=0.000) | 1 (ckpt✓)
- `e6b_cub_s0_simgcd`: queued
- `e6b_cub_s0_bacon`: queued

### `nguyentranminhtam04` (`e6b-traj-outputs`) — 1/10 xong
- `e6b_c100_s0_bacon`: **DONE**
- `e6b_c100_s0_simgcd`: ep 050/100 | loss=4.371 (cls=0.364 clu=1.289 srd=0.000 pe=0.000) | 4 (ckpt✓)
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
