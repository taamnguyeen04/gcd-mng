# MNG Controlled Validation Campaign (`NCD_GCD (2).docx`)

Thư mục này chứa toàn bộ mã nguồn, dữ liệu raw, log sự kiện hợp nhất, biểu đồ và báo cáo của chiến dịch kiểm chứng có kiểm soát **E1–E6** cho phương pháp **Mutual Normalized Grouping (MNG / MNG-2p)**.

## Trạng thái hiện tại (`2026-12-31 06:22 GMT+7`)
- **Local validation (i7 CPU + RTX 4050 6 GB):** **9/9 hoàn tất** (`E1`, `E2`, `E3`, `E4`, `E5A`, `E5B`, `E5C`, `E6A`, `E6C`).
- **Modal RLCD:** **6/6 hoàn tất & đã chấm** (`rlcd_herb_s{0,1,2}_200ep_dinov2`, `rlcd_in100_s{0,1,2}_200ep_dino1_dlr`).
- **Modal E6B Trajectory (`ep 0,1,5,10,20,50,100`):** **16/26 hoàn tất** (`14` đã tải & chấm trong `e6b_trajectory_scores.csv`, `1` đang tải `e6b_c100_s1_bacon`, `10` đang chạy/chờ trên `tam05`, `tam01`, `nguyentranminhtam04`).

## Cấu trúc thư mục
- `data/` — 12 bảng kết quả raw CSV/JSON (`e1`–`e6c`).
- `merge_logs/` — 36 file nén `.csv.gz` lưu lịch sử từng bước gộp cụm của E4.
- `estimator_logs/` — log chẩn đoán per-class của bộ ước lượng tỷ lệ `r` trong E5C.
- `predictions/` — file `.npz` dự đoán cục bộ phục vụ kiểm chứng chéo E1.
- `figures/` — biểu đồ xuất từ raw CSV (`figA_e1_sorted_sizes.png`, `figC_e3_ir_sweep.png`, `figD_e4_volume_mechanism.png`, `figE_e5bc_sensitivity_stress.png`, `figF2_e6b_trajectories.png`).
- `e3_pools/` — đặc trưng pool trước khi tạo mất cân bằng cho E3 (CIFAR-100: 50k, ImageNet-100: 126.7k).
- `e6b_runs/` — đặc trưng & summary từng mốc epoch của các lượt E6B đã tải về.
- `scripts/` — toàn bộ script tái lập (không sửa `mng_group.py` hay 4 repo gốc).
- `tables.md` — toàn bộ bảng số tự sinh từ CSV raw (`build_campaign_report.py`).
- `claim_evidence_matrix.md` — ma trận đối chiếu giả thuyết ↔ bằng chứng (`supported / partial / not supported`).
- `paper_revision_notes.md` — đề xuất chỉnh sửa chi tiết cho bản thảo IJCAI-27.
- `manifest.json` — checksum SHA-256, kích thước, git commit, số dòng từng file kết quả.
- `PROGRESS_LIVE.md` — dashboard giám sát Modal mỗi 30 phút (tự đồng bộ lên Drive).

## Lệnh tái lập chính
```powershell
# E6A audit
D:\gcd-hosts\venv-hosts\Scripts\python.exe scripts\run_e6a_audit.py
# E1, E2, E4, E5A/B/C, E6C
D:\gcd-hosts\venv-hosts\Scripts\python.exe scripts\run_e1_e2_e4_e5_e6ac.py --tasks all
# E3 controlled IR sweep (local RTX 4050)
D:\gcd-hosts\venv-hosts\Scripts\python.exe scripts\extract_and_run_e3.py
# E6B scoring & tables/plots
D:\gcd-hosts\venv-hosts\Scripts\python.exe scripts\score_e6b_traj.py
D:\gcd-hosts\venv-hosts\Scripts\python.exe scripts\build_campaign_report.py
D:\gcd-hosts\venv-hosts\Scripts\python.exe scripts\make_fig_d_e.py
```

## Ràng buộc đã tuân thủ
- Không sửa `mng_group.py` và không sửa 4 repo gốc `D:\gcd-hosts\{BaCon, SimGCD, Alo_SelEx, Alo_SEAL}`.
- Không dùng profile Modal `wstwoplh13`; không vượt `$30.00/tháng` mỗi tài khoản Modal.
- Mọi con số bất lợi hoặc hạn chế được báo cáo trung thực trong `claim_evidence_matrix.md`.
