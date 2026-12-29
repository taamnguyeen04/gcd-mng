# gcd-mng — Repo độc lập cho hướng ProtoTail bản MNG

Repo này tách riêng mã nguồn của hướng **MNG** (`ProtoTail` bản `v14`) khỏi `D:\gcd-hosts` để 3 hướng nghiên cứu (`gcd-ood`, `gcd-mng`, `gcd-plda`) không còn sửa chung code.

## Cấu trúc repo

- `BaCon/` — bản gốc sạch (`f602de5a`) để đối chiếu. **Không chứa** `prototail-kit/` (thuộc hướng OOD).
- `SimGCD/` — bản gốc sạch (`f843f27`, `upstream/main`) để đối chiếu.
- `Alo_SelEx/` — bản gốc sạch (`d8107b5`, `upstream/main` tag `v2.0`) để đối chiếu. **Không chứa** `prototail/` (thuộc hướng OOD).
- `Alo_SEAL/` — bản gốc sạch (`d49f3c5`, `upstream/main`) để đối chiếu. **Lưu ý: hướng MNG chưa chạy trên SEAL.**
- `chung/v14/` — **15 file `.py` của v14** (giữ nguyên bố cục để script tìm `worktree_v8` ngay cạnh mình) và **`chung/v14/worktree_v8/`** là **trainer thật sự đã tạo ra kết quả MNG** (sao chép nguyên trạng từ `D:\gcd-hosts\Ke_hoach_y_tuong_1_2\v14\worktree_v8`, đã bỏ `.git`, `__pycache__`, ảnh, log, checkpoint, `.npz`).
- `chung/chay_va_luu.py` — wrapper chạy lệnh train, tự lưu `code.zip`, `info.json`, `log.txt` vào `runs\<ngày_giờ>_<mô hình>_<dữ liệu>_<phương pháp>_s<seed>\` và ghi thêm 1 dòng vào `runs.csv`.
- `docs/v14/` — các file `.md`, `.csv`, `.txt` nhỏ của đợt `v14` (yêu cầu, báo cáo, bảng kết quả).

## Quy ước môi trường & dữ liệu

- Môi trường Python vẫn dùng ở chỗ cũ: `D:\gcd-hosts\venv-hosts\Scripts\python.exe`.
- Dữ liệu ảnh, checkpoint và kết quả cũ vẫn đọc ở `D:\gcd-hosts` (chỉ đọc).
- Từ giờ mọi chỉnh sửa code của hướng MNG chỉ thực hiện trong repo `D:\gcd-huong\gcd-mng`.
- Xem mốc commit gốc chung tại [BASELINE.md](BASELINE.md) và `D:\gcd-huong\BASELINE_CHUNG.md`.