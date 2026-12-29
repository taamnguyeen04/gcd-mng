# Yêu cầu cho agent: Bước 14 (v14), gom nhóm mới và train với nhóm mới

Thư mục làm việc: `D:\gcd-hosts\Ke_hoach_y_tuong_1_2\v14`. Chỉ ghi file trong thư mục này. Không sửa 3 repo nền và không sửa `a6000_worktree` (chỉ đọc). Không dùng PLDA và SW-GCD.

**Yêu cầu này thay cho `v13\yeu_cau_agent_chon_ban.md`.** Chỗ nào khác với yêu cầu bước 12 và 13 thì theo file này.

## Vì sao đổi hướng

Tam nói đúng: các tập đang thắng (Aircraft, Cars, CUB) chỉ có độ lệch 10. Trên các tập lệch cao, Claude đo lại và thấy bốn điểm yếu:

1. **Khâu gom nhóm làm mất nhiều điểm nhất.** Cùng một đặc trưng, nếu biết tâm lớp thật thì D_U All là 86,8 trên ImageNet-100-LT, còn Cap-Ward chỉ được 71,9. Lớp khổng lồ bị cắt thành nhiều cụm, lớp nhỏ bị nuốt.
2. **Khi train, các lớp Novel nhỏ bị kéo dính vào nhau.** Loss nhãn giả của chính BaCon lấy nhãn từ đầu phân lớp. Trên ImageNet-100-LT, 72% trọng số kéo của ảnh Novel (92% với lớp Novel nhỏ) là kéo về ảnh khác lớp. Với nhóm mới, hai số này là 37% và 54%.
3. **Loss `pt9_w30l` dùng nhóm Cap-Ward và 2 tâm cho mỗi lớp Novel**, nên 76% số cặp ảnh cùng lớp trên ImageNet-100-LT bị đẩy ra xa nhau.
4. **Bản gốc mình chạy lại còn yếu hơn số đã công bố.** Trên ImageNet-100-LT, k-means trên Test: BaCon công bố 83,7 ([bài BaCon](https://arxiv.org/pdf/2310.01376), DINO ViT-B/16), mình chạy lại chỉ được 77,5 đến 78,2 dù DINOv2 mạnh hơn. Một lượt cũ (seed 0, 50 epoch) có learning rate của backbone nhân 0,1 thì được 82,9. Nhiều khả năng learning rate của tác giả hợp với DINO nhưng quá cao cho DINOv2.

**Mốc cần vượt** (cùng cách đo: k-means trên Test cân bằng, All; **chỉ cột k-means trên Test của mình được đặt cạnh các số này**, MNG dùng nhãn D_L nên phải ở bảng riêng, nơi mọi host đều được gom bằng cả hai cách): ImageNet-100-LT lệch 256 là 83,7 (BaCon) và 88,4 ([LTL](https://arxiv.org/pdf/2506.06965)); CIFAR-100-LT lệch **100** là 67,2 và 74,4. Vì vậy từ bước này CIFAR-100-LT chạy ở **độ lệch 100** (tên trong lượt chạy: `c100ir100`); các lượt lệch 50 cũ (`c100`) vẫn giữ làm mức lệch thứ hai.

Cách sửa cho ba điểm đầu là **một cách gom nhóm mới** (tên tạm **MNG**, file `mng_group.py`): chia ảnh thành 5C tâm nhỏ, nối các tâm nhỏ theo láng giềng chung chứ không theo kích thước, mỗi lớp Known là một neo có sức chứa giới hạn, hai neo không bao giờ nhập vào nhau, phần không nối được với neo nào trở thành Novel. Multi-Prototype là các tâm nhỏ, Tail-Aware là cách nối không phụ thuộc kích thước, OOD và Pseudo Known/Novel là neo có giới hạn. Cách gom này **đã khoá** từ trước khi viết yêu cầu này.

**Đã đo (All, trung bình các seed, 3 lần gom cụm mỗi lượt).** Mỗi ô là k-means / k-means bán giám sát / Cap-Ward / **MNG**:

| Tập, đặc trưng | D_U | Test |
|---|---|---|
| ImageNet-100-LT (lệch 213), BaCon, 3 seed | 65,3 / 67,4 / 71,3 / **76,8** | 77,5 / 73,7 / 79,9 / **82,5** |
| ImageNet-100-LT, SimGCD, 3 seed | 54,3 / 56,1 / 54,2 / **64,2** | 66,2 / 63,8 / 63,9 / **73,6** |
| ImageNet-100-LT, BaCon đúng script tác giả, 1 seed | 65,2 / 66,3 / 70,8 / **77,1** | 78,2 / 78,2 / 81,7 / **82,6** |
| ImageNet-100-LT, BaCon, backbone chậm (lr x 0,1), 1 seed, 50 epoch | 65,5 / chưa đo / 77,6 / **81,9** | 82,9 / chưa đo / 88,9 / **89,4** |
| CIFAR-100-LT (lệch **100**), SelEx, 1 seed | 54,7 / 64,8 / 63,1 / **70,0** | 71,0 / 70,3 / 72,2 / **77,5** |
| CIFAR-100-LT (lệch **100**), DINOv2 chưa train | 46,5 / 65,3 / 55,4 / **73,3** | 70,5 / 71,1 / 72,7 / **79,2** |
| CIFAR-100-LT (lệch 50), BaCon, 3 seed | 59,0 / 67,4 / 66,7 / **74,0** | 73,2 / 71,6 / 74,9 / **79,0** |
| Herbarium, BaCon + `pt9_w30l`, seed 2, epoch 30 | 36,9 / chưa đo / 41,5 / **47,0** | trùng D_U |
| ImageNet-100-LT, DINOv2 chưa train | 65,9 / 72,9 / 74,0 / **82,7** | 82,6 / 81,3 / 83,4 / **90,2** |

**Phần đuôi tính trên mọi lớp (Few = 1/3 số lớp ít ảnh nhất, cả Known lẫn Novel).** Mỗi ô là k-means / k-means bán giám sát / Cap-Ward / **MNG**, 3 lần gom cụm mỗi lượt:

| Tập, đặc trưng | Few trên D_U | Few trên Test |
|---|---|---|
| ImageNet-100-LT, BaCon, 3 seed | 33,7 / 45,5 / 48,1 / **63,4** | 67,3 / 63,1 / 70,6 / **74,2** |
| ImageNet-100-LT, SimGCD, 3 seed | 26,2 / 30,7 / 24,9 / **48,8** | 59,2 / 56,0 / 52,5 / **64,1** |
| CIFAR-100-LT (lệch 100), SelEx, 1 seed | 19,3 / 34,4 / 31,6 / **42,4** | 55,4 / 56,3 / 62,1 / **66,3** |
| CIFAR-100-LT (lệch 50), BaCon, 3 seed | 28,8 / 41,8 / 40,4 / **54,0** | 59,6 / 62,9 / 65,6 / **70,1** |

**Chỗ còn yếu, biết trước và phải báo:** nếu chỉ tính riêng lớp Novel hiếm nhất (uFew) thì MNG chỉ khá hơn trên ImageNet-100-LT và Cars. Trên D_U của CIFAR-100-LT, uFew của MNG thấp hơn hẳn: lệch 50 là 34,3 so với k-means 54,4 và Cap-Ward 52,5; lệch 100 (SelEx) là 35,0 so với 42,2 và 55,9 (hai tập này chỉ có 7 lớp Novel hiếm, nên một lớp đã là 14 điểm). Trên D_U của ImageNet-100-LT vẫn còn khoảng 20% số lớp Novel không có nhóm riêng (SimGCD: 44%). Hai dòng DINOv2 chưa train cho thấy đặc trưng gốc với MNG đang bằng hoặc hơn các mô hình đã train, nên bài phải có hai dòng này, và việc của phần C là làm cho train vượt được chúng.

**Đo lại sau góp ý của agent tối 25/12: Test không gom cụm.** Mọi cách gom đều lấy tâm từ D_U rồi gán từng ảnh Test về tâm gần nhất, nên không cách nào biết Test cân bằng hay lệch. Mỗi ô là Test All, trung bình 3 lần gom cụm:

| Tập, đặc trưng | Đầu phân lớp | k-means | SSKM | Cap-Ward | MNG- | **MNG** |
|---|---|---|---|---|---|---|
| ImageNet-100-LT, BaCon, 3 seed | 60,2 | 66,6 | 68,9 | 72,7 | 75,8 | **77,9** |
| ImageNet-100-LT, SimGCD, 3 seed | 56,6 | 58,6 | 59,9 | 57,9 | 63,2 | **67,0** |
| CIFAR-100-LT (lệch 100), SelEx, 1 seed | không có | 56,0 | 65,3 | 64,2 | 67,4 | **72,8** |
| CIFAR-100-LT (lệch 50), BaCon, 3 seed | 65,8 | 60,1 | 68,3 | 67,5 | 72,5 | **75,9** |
| CIFAR-100-LT (lệch 100), DINOv2 chưa train | không có | 46,9 | 63,6 | 57,3 | 70,8 | **75,3** |
| ImageNet-100-LT, DINOv2 chưa train | không có | 67,6 | 72,9 | 76,5 | 80,6 | **83,4** |

**Ba điều về giới hạn sức chứa phải ghi trong bài:** (1) trên D_U, kích thước dự kiến của lớp Known lấy bằng số ảnh có nhãn, tức là dùng giao thức "gán nhãn một nửa"; (2) đoán thừa 2 đến 3 lần thì D_U All chỉ đổi từ +0,8 đến −3,6 điểm, nhưng đoán thiếu một nửa thì mất 1 đến 20 điểm, nên khi không biết tỷ lệ gán nhãn thì phải dùng bản MNG- (đo trên 6 bộ đặc trưng); (3) trên Test, MNG được cho biết các lớp bằng nhau (N/C). Cap-Ward cũng dùng N/C, còn k-means, SSKM và MNG- thì không.

Bước này kiểm hai việc: (B) kết quả trên có giữ được trên **mọi** lượt đã có hay không, chỉ cần CPU; (C) đưa nhóm mới vào loss thì train có tốt hơn BaCon gốc hay không, cần Kaggle qua đêm.

## A. Chuẩn bị (CPU, khoảng 3 phút)

```powershell
cd D:\gcd-hosts\Ke_hoach_y_tuong_1_2\v14
$py = "D:\gcd-hosts\venv-hosts\Scripts\python.exe"
& $py -X utf8 01_make_worktree.py --src D:\gcd-hosts\research_redesign\a6000_worktree --dst worktree_v8
& $py -X utf8 02_check_v14.py --work worktree_v8 --old_dir ..\v13
& $py -X utf8 kaggle_v14.py plan
& $py -X utf8 kaggle_v14.py dry --kernel 0
& $py -X utf8 kaggle_v14.py dry --kernel 9
```

`02_check_v14.py` phải in `ALL PASS`. Nếu không thì dừng và báo lại. (Tối 25/12 Claude thêm phần lưu checkpoint vào `01_make_worktree.py`, `resume_ckpt.py` và `02_check_v14.py`. Đã tạo `worktree_v8` trước đó thì chạy lại hai lệnh `01` và `02`. Kernel Kaggle đã đẩy thì để nguyên: khi không bật cờ `--ckpt_every`, kết quả train giống hệt.)

**Đẩy kernel 0 (phần C) trước, rồi làm phần B trong lúc chờ.**

## B. Chấm lại mọi lượt đã có bằng CPU (khoảng 1 giờ, để chạy nền)

```powershell
& $py -X utf8 score_mng.py --list        # vài giây, xem tìm thấy lượt nào, thiếu lượt nào
& $py -X utf8 score_mng.py               # khoảng 10 đến 60 giây mỗi lượt, Herbarium 3 đến 5 phút
```

- Script chỉ dùng CPU. Dừng giữa chừng rồi chạy lại vẫn được, lượt đã chấm không phải chấm lại.
- `--list` thiếu lượt nào mà máy có (ví dụ còn trong file nén) thì giải nén vào đúng chỗ rồi chạy lại. Không đổi tên lượt.
- Khi k5, k6, k7 của bước 13 (Herbarium gốc) tải về xong thì chạy lại lệnh thứ hai.
- Bảng so trên cùng đặc trưng: đầu phân lớp (HEAD), k-means, k-means bán giám sát (SSKM), Cap-Ward, MNG, MNG không giới hạn sức chứa (MNG-), và bốn cột `-ind` (tâm lấy từ D_U, ảnh Test gán về tâm gần nhất, không gom cụm trên Test, áp dụng giống nhau cho k-means, SSKM, Cap-Ward, MNG).

**Luật G, đặt trước khi chạy trên máy Tam.** "Cũ tốt nhất" = cách cao nhất trong HEAD, k-means, SSKM, Cap-Ward của từng tập, từng host. Chỉ tính các lượt gốc, và bỏ 4 lượt đã dùng để chọn cách gom (BaCon seed 0 của Aircraft, Cars, CUB, CIFAR-100-LT).

| Luật | Điều kiện |
|---|---|
| G1 | Từng tập ImageNet-100-LT, CIFAR-100-LT (lệch 100 và lệch 50), Herbarium: MNG hơn cách cũ tốt nhất ít nhất 2,0 ở D_U All và 1,0 ở Test All |
| G2 | Từng tập Aircraft, Cars, CUB: MNG không kém cách cũ tốt nhất ở cả D_U All và Test All |
| G3a (chỉ để biết được viết gì) | Chỉ được viết "giúp các lớp ở đuôi" cho tập mà Few (1/3 số lớp ít ảnh nhất, cả Known lẫn Novel) không kém cách cũ tốt nhất ở cả hai phần. Claude mới xem ImageNet-100-LT và CIFAR-100-LT, cả hai đạt |
| G3b (chỉ để biết được viết gì) | Chỉ được viết "giúp lớp Novel hiếm" cho tập mà uFew không kém cách cũ có All tốt nhất ở cả hai phần. Theo 23 lượt đã đo thì chỉ ImageNet-100-LT và Cars đạt |

| G4 (chỉ để biết được viết gì, thêm tối 25/12) | Chỉ được viết "hơn trên Test" cho tập mà **MNG-** cũng hơn cách cũ tốt nhất ít nhất 1,0 ở Test All. Chỉ được viết "hơn khi không gom cụm Test" cho tập mà MNG-ind hơn cả HEAD và ba cột `-ind` còn lại. Claude đã xem ImageNet-100-LT và CIFAR-100-LT, cả hai đạt; Aircraft, Cars, CUB chưa xem |

Phần Claude đã xem trước: các lượt trong bảng trên và BaCon seed 3 của Aircraft, Cars, CUB. Phần chưa ai xem: Herbarium gốc, SelEx lệch 50, BaCon và SimGCD ở CIFAR-100-LT lệch 100 (có sau kernel 9 và 15), và Aircraft, Cars, CUB ở các seed và host còn lại.

**Agent tự kiểm giúp ba điều** (mỗi điều một dòng trong báo cáo): `mng_group.py` không nhận nhãn D_U hay nhãn Test ở bất kỳ đâu; đảo thứ tự ảnh của D_U rồi chạy lại một lượt thì All lệch không quá khoảng 1,5 điểm; điểm k-means và Cap-Ward của một lượt cũ khớp với bảng cũ của bước đó.

## C. Kaggle qua đêm (khoảng 110 giờ quota, trong đó khoảng 36 giờ là bản gốc cần cho bảng dù chọn bản nào)

```powershell
& $py -X utf8 kaggle_v14.py build --kernel 0 --push --user <user>
& $py -X utf8 kaggle_v14.py fetch --ref <user>/v14-pt-k0 --dst runs_r14\_smoke
& $py -X utf8 kaggle_v14.py build --kernel 1 --push --user <user>        # rồi 2 đến 20
& $py -X utf8 kaggle_v14.py fetch --ref <user>/v14-pt-k1 --dst runs_r14\kaggle
```

**Các nhánh** (host là BaCon; loss giữ nguyên mọi siêu tham số của `pt9_w30l`, chỉ thay cách gom nhóm):

| Tên | Nghĩa |
|---|---|
| `pt14` | nhóm mới trong loss, bắt đầu như cũ (epoch 30, Herbarium epoch 20) |
| thêm `e` | bắt đầu từ epoch 0, chỉ cho ImageNet-100-LT và CIFAR-100-LT vì đặc trưng DINOv2 gốc ở đó đã gom tốt |
| thêm `r` | từ lúc loss của mình bắt đầu thì tắt loss nhãn giả của BaCon, tức nhóm mới thay luôn nhãn giả của đầu phân lớp |
| thêm `s` | learning rate của backbone nhân 0,1. `slow` là BaCon gốc chỉ đổi điều này, `simgcdslow` là SimGCD gốc chỉ đổi điều này |

| Kernel | Nội dung | Ước tính |
|---|---|---|
| **0** | Chạy thử 2 epoch: ImageNet (`er`), CIFAR-100 lệch 100 (chậm), CUB (`r`) | dưới 1,7 giờ |
| 1, 2 | ImageNet-100-LT seed 0, 1: `pt14e`, `pt14er` | 4,7 giờ |
| 3, 4 | CIFAR-100-LT lệch 100 seed 0, 1: `pt14e`, `pt14er` | 4,7 giờ |
| 5, 6 | ImageNet-100-LT seed 0, 1: `slow`, `pt14ers` | 4,7 giờ |
| 7, 8 | CIFAR-100-LT lệch 100 seed 0, 1: `slow`, `pt14ers` | 4,7 giờ |
| 9 | CIFAR-100-LT lệch 100, BaCon gốc seed 0, 1 (mọi luật trên tập này cần nó) | 4,7 giờ |
| 10, 11 | Herbarium seed 0, 1: `pt14`, `pt14r` | 6,7 giờ |
| 12, 13 | ImageNet-100-LT và CIFAR-100-LT lệch 100, `pt14es`, seed 0, 1 | 4,7 giờ |
| 14 | ImageNet-100-LT, `simgcdslow` seed 0, 1 | 3,7 giờ |
| 15 | CIFAR-100-LT lệch 100, SimGCD gốc và `simgcdslow`, seed 0, 1 | 7,9 giờ |
| 16, 17 | Cars, Aircraft, CUB seed 0, 1: `pt14`, `pt14r` | 5,2 giờ |
| 18 | SimGCD gốc trên Cars và Aircraft, 3 seed, `memax` đúng của tác giả | 5,9 giờ |
| 19, 20 | CIFAR-100-LT lệch 100 seed 2: BaCon gốc; SimGCD gốc | 4,7 và 4 giờ |
| 21 | CIFAR-100-LT lệch 100, SelEx 3 seed. **Chỉ đẩy sau khi v12 k0 (chạy thử SelEx) đạt** | 7,9 giờ |

Thứ tự ưu tiên: 0, rồi 1 đến 9, rồi 10 đến 15, rồi 16 đến 20, cuối cùng 21. Tài khoản: `tam07` đến `tam13`, `tam24`, `tam25` đến `tam31`, mỗi tài khoản tối đa hai kernel cùng lúc. Không dùng `tam15`, `tam21`. Muốn chạy thêm trên Modal thì theo mục C2. Tài khoản cần còn ít nhất 6 giờ quota cho mỗi kernel (k10, k11 cần 8 giờ; k15, k21 cần 10 giờ).

Quota Kaggle tính theo tuần và phần còn lại sẽ mất khi sang tuần mới (theo Claude nhớ là 07:00 sáng thứ Bảy giờ Việt Nam, agent xem lại trên trang quota của tài khoản). Vì vậy đẩy được bao nhiêu kernel theo thứ tự trên thì đẩy ngay trong tối nay.

**Điểm dừng để không lặp thêm vòng.** Khi quota đã sang tuần mới, kernel nào trong nhóm 10, 11, 12, 13, 16, 17 chưa đẩy thì **chờ**: chấm k1 đến k9 bằng phần D trước. Nếu T1 trượt ở cả `pt14e` lẫn `pt14er`, và trượt cả ở bản backbone chậm, thì không đẩy nhóm này nữa (bớt khoảng 33 giờ). Các kernel bản gốc (14, 15, 18 đến 21) vẫn đẩy vì bảng nào cũng cần. Nếu mọi luật đạt thì vòng cuối chỉ còn seed 2, Claude ước tính khoảng 20 giờ, chưa tính việc gắn loss vào SimGCD.

**Kernel 0 phải có đủ các điều sau rồi mới đẩy tiếp:**

| Phải thấy | Ở đâu |
|---|---|
| Cả 3 lượt có `final_features.npz`, loss hữu hạn, không có `Traceback` | đầu ra k0 |
| ImageNet: dòng `[PROTO-EVIDENCE ep0]` có `'group': 'mng'`, `'groups': 100`, `mng_k` 24, `mng_m` 6, `novel_groups` 50, `largest` khoảng 1.200, `known_share` khoảng 0,36 | `run.log` |
| CIFAR-100 lệch 100: cùng dòng đó, `mng_k` 19, `mng_m` 5, `novel_groups` 20, `largest` khoảng 400, `known_share` khoảng 0,67; có dòng `[BACON LP-FT/M1] ON (... bb_lr_scale=0.1)` | `run.log` |
| `pe=` lớn hơn 0 ngay từ epoch 1 ở ImageNet và CIFAR-100, từ epoch 2 ở CUB | dòng `ep ...` |
| `soft_until` bằng 0 ở ImageNet, bằng 1 ở CUB, bằng 1000000000 (không tắt) ở CIFAR-100 | `summary.json` |

Khác một trong các số trên quá 20% thì dừng và gửi log. Lỗi nhỏ về đường dẫn hay thư viện thì agent tự sửa và ghi lại file cùng dòng. Trong lúc chạy chỉ dừng kernel khi có NaN hoặc `Traceback`; một mốc điểm xấu không phải lý do để dừng.

## C2. Modal, có lưu checkpoint và tự chạy tiếp (chỉ khi Tam nêu tên tài khoản)

Trước đây Modal thu máy giữa chừng thì lượt train chạy lại từ epoch 1 (ví dụ `pt11_free` của `v13m`, mất 50 epoch). `modal_v14.py` sửa việc này: cứ 5 epoch trainer ghi `last.pt` (trọng số, optimizer, scheduler, scaler, trạng thái ngẫu nhiên, ngân hàng prototype), file được lưu ngay lên volume; Modal tự khởi động lại lượt đó và trainer tự nạp `last.pt` để đi tiếp. Mất nhiều nhất khoảng 5 epoch.

```powershell
& $py -m modal run modal_v14.py::check                                   # volume của tài khoản có dữ liệu nào
& $py -m modal run modal_v14.py::prep --sets "in100,c100"                # tải phần còn thiếu; PowerShell cần ngoặc kép
& $py -m modal run modal_v14.py::drill                                   # khoảng 0,3 USD, phải in DRILL PASS
& $py -m modal run modal_v14.py::launch --kernels 1 --budget <USD> --dry
& $py -m modal run --detach modal_v14.py::launch --kernels 1 --budget <USD>
& $py -m modal run modal_v14.py::status
& $py -m modal run modal_v14.py::fetch --dst runs_r14/modal
```

- **`drill` phải đạt trên từng tài khoản trước khi `launch`.** Nó train 2 epoch, tự giết lượt chạy sau epoch 1, rồi chờ Modal chạy lại. Đạt nghĩa là lưu, chạy lại và nạp checkpoint đều hoạt động thật trên GPU.
- Chỉ dùng tài khoản Tam nêu, không bao giờ dùng `wstwoplh13`. `--budget` là số credit miễn phí còn lại trong tháng của tài khoản đó, xem trên trang billing trước mỗi lần `launch`. Tổng chi trong tháng không quá 30 USD mỗi tài khoản. Nhiều lần `launch` thì trừ dần.
- Chi phí ước tính: ImageNet-100-LT và CIFAR-100-LT khoảng 2,8 USD và 2,3 giờ mỗi lượt (một kernel hai lượt là 5,6 USD); Cars, Aircraft, CUB khoảng 0,8 đến 1,2 USD mỗi lượt. Mỗi lượt có trần số phút, tính gộp mọi lần chạy lại.
- Thứ tự nên đưa lên Modal: kernel 1, 2, 5, 6 (ImageNet-100-LT, quyết định T1 và T2), rồi 3, 4, 7, 8, 9. **Kernel nào đưa lên Modal thì không đẩy lên Kaggle nữa.** Kernel 0 (smoke) vẫn phải đạt trước. Herbarium (10, 11) và SelEx (21) chỉ chạy trên Kaggle.
- Lượt bị dừng hẳn thì gõ lại đúng lệnh `launch`: lượt xong được bỏ qua, lượt dở đi tiếp từ checkpoint. Bốn lần lỗi liên tiếp ở cùng một epoch thì script tự thôi; sửa xong thì thêm `--force`.
- Không có `best.pt`: muốn chọn epoch tốt nhất thì phải nhìn nhãn Novel hoặc Test, tức là rò rỉ dữ liệu. Mọi bảng dùng epoch cuối.
- Báo cáo ghi rõ lượt nào chạy trên Modal (L4), lượt nào trên Kaggle (T4), và số lần chạy lại (`attempts.json`).

## C3. Đêm 25/12 (Tam đã đồng ý chạy Modal): seed 2 và Herbarium 200 epoch

**Seed 2 trên Modal**, trong khi seed 0 và 1 (k1, k2, k5, k6) chạy trên Kaggle: `pt14e`, `pt14er`, `slow`, `pt14ers` trên ImageNet-100-LT và CIFAR-100-LT lệch 100, tám lượt, khoảng 22,6 USD. Luật đặt trước khi có số: R, T1, T2 trên hai tập này đọc bằng 3 seed nếu đủ cả tám lượt; thiếu lượt nào thì chỉ đọc seed 0 và 1 (tạm để thư mục seed 2 ngoài `--roots`).

**Herbarium 200 epoch trên Modal.** Các bài GCD tính Herbarium theo trung bình trên ảnh. Tính như vậy, SimGCD gốc của ta (50 epoch) được 51,9 và 56,3 khi gom bằng MNG; số công bố với DINOv2 là SimGCD 58,7, CiPR 59,2, RLCD 60,2 (bảng 1, arxiv.org/pdf/2506.02334). Tác giả SimGCD train 200 epoch, ta mới train 50. Lượt này để biết 200 epoch có bù được khoảng cách không.

```powershell
& $py -m modal run modal_v14.py::prep --sets "herb"                                   # tải Herbarium, thu nhỏ, gói thành một file; CPU
& $py -m modal run modal_v14.py::drill --run v14_smoke_herb_s0_2ep_simgcd             # khoảng 0,7 USD, phải in DRILL PASS
& $py -m modal run --detach modal_v14.py::launch --runs v14_herb_s0_200ep_simgcd --budget <USD>
& $py -m modal run --detach modal_v14.py::launch --runs v14_herb_s0_200ep_bacon --budget <USD>     # tài khoản thứ hai
```

- Ước tính: SimGCD khoảng 9,6 giờ và 12 USD (trần 18,2 USD), BaCon khoảng 10,7 giờ và 13,3 USD (trần 20,3 USD). Đây là suy từ tốc độ T4, chưa đo trên L4. Vì vậy sau `drill`, xem số giây mỗi epoch trong `run.log`: dưới 220 giây thì `launch`; từ 220 giây trở lên thì dừng và báo, vì lượt chạy sẽ chạm trần.
- Mỗi lượt một tài khoản. SimGCD trước; BaCon chỉ chạy khi còn tài khoản thứ hai đủ credit.
- `prep` báo không tải được từ Kaggle thì tải file zip `parkjohnychae/herbarium-2019` về máy rồi `modal volume put bacon-storage <file.zip> herb.zip`, và chạy lại `prep`.
- `score_mng.py` có thêm bảng "Herbarium 19, average over images", đặt cạnh số công bố. Hai lượt 200 epoch chỉ dùng cho bảng này, không vào luật G, R, T.
- Đặt trước khi có số: báo cả hai cách chấm (theo ảnh và theo lớp), cả HEAD lẫn MNG, dù kết quả ra sao.

## D. Chấm các lượt mới và luật chọn

```powershell
& $py -X utf8 score_mng.py --roots "D:\gcd-hosts\Ke_hoach_y_tuong_1_2;D:\gcd-hosts\research_redesign\evidence"
```

Mọi lượt đều chấm bằng MNG, giá trị so là trung bình của Test All và D_U All, seed 0 và 1. Script tự in phần này.

| Luật | Nội dung (đặt trước khi chạy) |
|---|---|
| R | Chọn **một** bản cho mọi tập: bản có `r` nếu trung bình trên bốn khối (ImageNet, CIFAR-100, Herbarium, trung bình Air/Cars/CUB) cao hơn bản không có `r` |
| T1 | Bản được chọn (`pt14e` hoặc `pt14er`) hơn BaCon gốc ít nhất 1,0 tính trung bình hai tập ImageNet-100-LT và CIFAR-100-LT lệch 100, và không tập nào âm |
| T2 | `slow` hơn BaCon gốc ít nhất 1,0 trên **từng** tập. Đạt thì learning rate này dùng cho **mọi** phương pháp trên hai tập đó, kể cả bản gốc BaCon và SimGCD, và T1 đọc lại là bản `s` trừ `slow` |
| T3 | Bản được chọn (`pt14` hoặc `pt14r`) không kém BaCon gốc trên Herbarium và trên trung bình Air/Cars/CUB |

Hai luật thêm tối 25/12, trước khi đẩy kernel nào, chỉ quyết định **được viết gì**, không đổi R, T1, T2, T3:

| Luật | Nội dung |
|---|---|
| T4 | Chỉ được viết "loss làm đặc trưng tốt hơn" nếu bản mà T1 đọc cũng không kém bản gốc của nó khi chấm bằng **k-means** và khi chấm bằng **Cap-Ward** (mỗi cách: trung bình Test All và D_U All, trung bình hai tập). Không đạt thì chỉ được viết "loss có ích khi đi cùng cách gom mới" |
| T5 | Chỉ được viết "train có ích trên ImageNet-100-LT" (hoặc CIFAR-100-LT) nếu bản mà T1 đọc không kém DINOv2 chưa train, cùng gom bằng MNG, trên tập đó |

Script in thêm bảng "Training, the same differences with every scorer": cùng các hiệu số đó, chấm bằng k-means, SSKM, Cap-Ward, MNG-, MNG, MNG-ind.

- T1 và T3 đạt: phương pháp cuối gồm cả cách gom và loss. Claude soạn gói chạy bảng cuối.
- T1 trượt: phương pháp cuối chỉ là cách gom nhóm trên host gốc, loss chuyển sang phần phân tích. Không sửa thêm loss.
- Luật nào trượt thì báo trượt, không chỉnh lại sau khi đã xem số.

**Dự báo của Claude trước khi chạy:** G1 và G2 nhiều khả năng đạt. T2 nhiều khả năng đạt trên ImageNet (một seed cũ, 50 epoch: BaCon hơn 5,1 ở D_U và 7,2 ở Test, SimGCD hơn 8,3 và 8,0), CIFAR-100 chưa biết. T1 khoảng một nửa. Đích của cả bước là một bản đã train hơn được DINOv2 chưa train với cùng cách gom; script in sẵn dòng này.

## E. Các kernel của bước 12 và 13

| Kernel | Làm gì |
|---|---|
| 6 kernel `pt11_free` (v12 k15, k16; v13 k13, k14, k17, k18 với `--model free`) | **Không đẩy.** Cái nào đã chạy thì để chạy hết, tải về |
| v13 k5, k6, k7 (Herbarium gốc) | Để chạy hết, tải về ngay, vì bảng nào cũng cần |
| v13 k15b, k16b, k19, k20 và v12 k1 đến k5, k10 đến k14, k17 đến k23 | **Giữ lại, không đẩy** (đều dùng loss cũ) |
| SelEx: v12 k0 rồi k6 đến k8, v13 k1 rồi k8 đến k10 | Vẫn cần. Đẩy v12 k0 và v13 k1 cùng tối nay nếu còn chỗ, phần còn lại sau khi đã đẩy hết v14 |
| v12 k9 (SelEx, CIFAR-100-LT lệch 50) | Giữ lại, v14 k21 (lệch 100) thay chỗ |
| v13 k11 | Để sau cùng |

## F. Báo cáo

**Ngay khi xong phần B** (tối nay), gửi `bao_cao_buoc14_cham_lai.md`: luật G đạt hay trượt, hai bảng All, phần "Rule G4", các bảng "Where the gain comes from", "The tail over all classes" và "Published format" (đúng dạng bảng 4 của BaCon và bảng 3 của LTL: Many / Med / Few / Std, tách Known và Novel, trên Test) của `report_mng\report_mng.md`, ba điều tự kiểm.

**Khi xong Kaggle**, gửi `bao_cao_buoc14.md`:

1. Những chỗ đã phải sửa, kèm file và dòng.
2. Toàn bộ `report_mng\report_mng.md`, gồm bảng lỗi (New Acc, N→K, N→N', tỷ trọng từng loại trên tổng lỗi, số lớp bị đói tâm) cho cả D_U và Test, và phần luật R, T.
3. Bảng kernel: tài khoản, số phút, giây mỗi epoch, quota còn lại.
4. Dòng `[PROTO-EVIDENCE refresh ...]` ở epoch đầu và cuối của mỗi lượt `pt14*`: `largest` và `known_share` thay đổi thế nào.
5. **Ý kiến của agent.** Nói thẳng, không cần đồng ý với Claude:
   - **Phát hiện:** tối đa 5 điều, mỗi điều kèm bằng chứng (số, file và dòng) và mức chắc chắn (cao, vừa, thấp). Ghi rõ điều nào đã kiểm, điều nào là suy đoán.
   - **Chỗ Claude có thể sai**, nhất là: cách gom mới có lợi thế không công bằng nào so với k-means và Cap-Ward không; bốn điểm yếu ở đầu file có đúng nguyên nhân không; bốn luật có chỗ nào dễ dãi không.
   - **Nếu là agent thì chọn hướng nào** cho bài IJCAI, và vì sao.
   - **Câu hỏi cho Tam hoặc Claude**, nếu có.

Khi tóm tắt cho Tam, luôn ghi cả kết quả k-means, D_U, Herbarium và uFew, kể cả khi chúng xấu.
