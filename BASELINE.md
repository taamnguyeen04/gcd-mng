# BASELINE — Mốc commit gốc của 4 mô hình trong `gcd-mng`

| Mô hình | Thư mục | Repo nguồn | Commit gốc | Ghi chú |
|---|---|---|---|---|
| **BaCon** | `BaCon/` | `D:\gcd-hosts\BaCon` | `f602de5a` | Bản BaCon gốc sạch (trước `8fc987fa`, vì `8fc987fa` đã chứa code multi-prototype / ProtoTail) |
| **SimGCD** | `SimGCD/` | `D:\gcd-hosts\SimGCD` | `f843f27` | `upstream/main` (`CVMI-Lab/SimGCD`) |
| **Alo_SelEx** | `Alo_SelEx/` | `D:\gcd-hosts\Alo_SelEx` | `d8107b5` | `upstream/main` (`SarahRastegar/SelEx`, tag `v2.0`) |
| **Alo_SEAL** | `Alo_SEAL/` | `D:\gcd-hosts\Alo_SEAL` | `d49f3c5` | `upstream/main` (`Visual-AI/seal`, trước commit PLDA/CW/SW-GCD). **Hướng MNG chưa chạy trên SEAL.** |

Nền trainer lịch sử tạo ra `chung/v14/worktree_v8`: repo `SimGCD`, nhánh `sowf-a6000-v1`, commit `81d6093` (cùng 2 file sửa chưa commit ở `D:\gcd-hosts\research_redesign\a6000_worktree`: `sowf_a6000/modal_sowf_t4.py`, `sowf_a6000/train_simgcd_killtest.py`). Xem thêm `D:\gcd-hosts\BASELINE_CHUNG.md`.