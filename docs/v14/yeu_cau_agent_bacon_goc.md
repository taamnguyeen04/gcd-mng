# BaCon đúng cài đặt của tác giả, DINO ViT-B/16 (26/12/2026, 17:30)

**Câu hỏi:** vì sao BaCon của mình thấp hơn BaCon công bố khi dùng cùng backbone (ImageNet-100-LT 78,1 so với 83,7; CIFAR-100-LT lệch 100 là 62,2 so với 67,2, k-means trên Test)?

Việc này chạy thêm vào bước 15, không thay việc nào. **Không dừng, không đẩy lại 4 lượt Herbarium và các kernel Kaggle đang chạy.** Không sửa `mng_group.py`.

## 1. Khác nhau giữa lượt cũ của mình và code tác giả

| | Lượt `dino1` của mình | Tác giả ([script](https://raw.githubusercontent.com/JianhongBai/BaCon/main/run_imagenet100.sh), [bacon.py](https://raw.githubusercontent.com/JianhongBai/BaCon/main/model/bacon.py)) |
|---|---|---|
| Epoch, batch | 100, 128 | 200, 256 |
| `alpha` (lấy mẫu Known) | 0,8 (theo bài báo, phụ lục C.3) | 0 trong script |
| Trung bình trượt tần suất lớp | 0,5 | không có |
| Epoch được báo cáo | epoch cuối | **epoch có Test cao nhất** (`Metrics with best model on test set`) |
| k-means | `n_init` 1, trung bình 3 seed | scikit-learn, `random_state=0`, `n_init` mặc định |

Chia dữ liệu không phải nguyên nhân: mình dùng đúng danh sách ảnh và seed chia 416 của họ. Cách chạy k-means cũng không đủ giải thích: chấm lại 6 lượt `dino1` bằng scikit-learn `n_init=10` ra 78,3 và 63,3. Còn lại hai khả năng: thời lượng train, và việc chọn epoch theo Test.

## 2. Hai lượt chạy

File mới trong `v14`: `modal_v8.py`, `modal_v14.py`, `score_mng.py`, `kmeans_tac_gia.py`.

| Lượt | Ước tính | Trần |
|---|---|---|
| `v14_in100_s0_200ep_dino1_orig` | 5,0 giờ, 6,2 USD | 8,0 USD |
| `v14_c100ir100_s0_200ep_dino1_orig` | 4,0 giờ, 5,0 USD | 6,3 USD |

Chọn tài khoản đã có sẵn `in100` hoặc `c100` và `dino` trên volume, số dư tháng 12 lớn hơn ước tính của lượt đó cộng 1 USD. Hai lượt có thể ở hai tài khoản, chạy song song. Không dùng `wstwoplh13`, không vượt 30 USD mỗi tài khoản trong tháng. Không đủ số dư thì báo lại, không tự chuyển sang Kaggle.

```powershell
cd D:\gcd-hosts\Ke_hoach_y_tuong_1_2\v14
modal run modal_v14.py::check
modal run modal_v14.py::launch --runs "v14_in100_s0_200ep_dino1_orig" --budget 7 --cap_factor 1.05 --dry
modal run --detach modal_v14.py::launch --runs "v14_in100_s0_200ep_dino1_orig" --budget 7 --cap_factor 1.05
modal run --detach modal_v14.py::launch --runs "v14_c100ir100_s0_200ep_dino1_orig" --budget 6 --cap_factor 1.05
```

Trong lệnh `--dry` phải thấy: `--epochs 200 --batch_size 256 --known_sampling_power 0 --freq_ema 0 --backbone dino_vitb16 --ckpt_every 5`. Sau khoảng 10 phút xem `status` và dòng `ep 005/200`: trên 100 giây mỗi epoch thì báo lại vì có thể chạm trần. Hết bộ nhớ GPU (chưa từng chạy batch 256 trên L4) thì dừng lượt đó và gửi `run.log`, không tự giảm batch.

## 3. Chấm điểm, sau khi cả hai lượt xong

```powershell
modal run modal_v14.py::fetch --dst runs_r14/modal
$py = "D:\gcd-hosts\venv-hosts\Scripts\python.exe"
& $py -X utf8 score_mng.py
& $py -X utf8 kmeans_tac_gia.py
```

`kmeans_tac_gia.py` chấm Test theo cách của tác giả ở epoch cuối, và lấy thêm epoch tốt nhất trong 20 lần đo (10 epoch một lần) từ `epoch_curve.csv`.

## 4. Luật đọc, đặt trước khi có số

Mốc: 83,7 (ImageNet-100-LT) và 67,2 (CIFAR-100-LT). "Khớp" nghĩa là không thấp hơn mốc quá 1,5 điểm. Xét riêng từng tập.

- **G1. Epoch cuối khớp** (`last_n_init_10`): khoảng cách do mình train ngắn. BaCon trong bảng DINO phải thay bằng cài đặt này, và cần thêm seed 1, 2 trước khi viết vào bài. Đẩy thêm hay không là do Tam quyết.
- **G2. Chỉ epoch tốt nhất khớp** (`curve_best`): phần lớn khoảng cách do cách báo cáo. Bài ghi rõ code công khai chọn epoch theo Test, còn mọi số của mình là epoch cuối.
- **G3. Cả hai đều không khớp:** khoảng cách chưa giải thích được. Bài chỉ so với các bản mình tự chạy, và ghi rõ bản tự chạy thấp hơn số công bố.

Ở cả ba trường hợp:
- `curve_best` chỉ để chẩn đoán, vì chọn epoch bằng Test là rò rỉ. Không đưa vào bảng kết quả, không tính MNG ở epoch đó.
- `curve_best` lấy từ 20 lần đo, còn tác giả đo cả 200 epoch, nên nó có thể thấp hơn cách của họ một ít.
- Không chạy lại hay đổi seed để lấy số đẹp hơn. Kém cũng báo.

## 5. Báo cáo, thêm mục "BaCon gốc" vào `bao_cao_buoc15.md`

1. Bảng từng tập: số công bố, `dino1` 100 epoch, `dino1_orig` epoch cuối, `dino1_orig` epoch tốt nhất (ghi epoch nào), rồi kết luận G1, G2 hay G3.
2. HEAD, RAW+KM, RAW+CW, MNG-, MNG của hai lượt mới trên cả Test và D_U, với All, Old, New, uFew.
3. Đường cong `raw_te_km` theo epoch (20 điểm) của từng lượt.
4. Số phút, số lần khởi động lại, tiền đã dùng, tài khoản nào.
5. **Ý kiến của agent**: còn khác biệt nào với code tác giả mà mình bỏ sót không, và nên viết câu so sánh với số công bố thế nào cho an toàn.
