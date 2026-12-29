# Bước 15: lượt chạy cuối cho bảng bài báo (26/12/2026)

Không thêm loss, không sửa `mng_group.py`. Bước này chỉ làm ba việc: đủ 3 seed cho Herbarium 200 epoch, kiểm luật chọn learning rate, và lấy số cùng backbone với các bài đã công bố. File mới trong `v14`: `modal_v8.py`, `kaggle_v14.py`, `score_mng.py` (đã cập nhật, không dùng bản cũ).

**Bản cập nhật 26/12, 11:30: ưu tiên Modal** (Tam yêu cầu). Nếu đã đẩy lượt nào theo bản 11:20 thì để nó chạy tiếp, không hủy, và không đẩy lại lượt đó ở nơi khác. Bản này gộp cả đánh giá thành phần vòng 2 (mục E), chỉ cần làm theo một file này.

## Thứ tự và mốc giờ

1. **Ưu tiên 1, đẩy ngay trong hôm nay, chạy song song:** 4 lượt Herbarium (mục A) và 6 lượt DINO (mục A2), đều trên Modal. Hai nhóm này quyết định có nộp IJCAI không.
2. **Ưu tiên 2, đẩy cùng lúc, không chờ ưu tiên 1:** kernel 23, 24, 25 trên Kaggle (Modal không tự tải được Cars và CUB); nhóm 22 và 26 trên Modal nếu còn tiền, không thì trên Kaggle.
3. **Ưu tiên 3, chỉ khi hai nhóm trên đã đẩy hết:** SelEx. Thiếu SelEx không giữ báo cáo lại.
4. **Báo cáo ngắn** ngay khi ưu tiên 1 xong: bảng Herbarium 3 seed và bảng D, không chờ các lượt khác. DINO xong trước (khoảng 2 đến 3 giờ sau khi đẩy): gửi bảng D ngay lúc đó, rồi gửi bảng Herbarium khi có đủ.
5. **18:00 ngày 27/12:** chốt với những gì đang có. Lượt nào chưa về thì ghi "chưa có", rồi làm mục E và báo cáo đầy đủ.

## A. Modal: Herbarium 200 epoch, seed 1 và 2 (khoảng 48 USD, 9,5 đến 12,5 giờ)

| Tài khoản | Còn lại | Lượt | Lệnh launch |
|---|---|---|---|
| `wsoneplh27` | 17,64 | BaCon s1 (khoảng 13,5 USD) | `--runs v14_herb_s1_200ep_bacon --budget 17 --cap_factor 1.05` |
| `hieuphanle04-four` | 16,48 | BaCon s2 (khoảng 13,5 USD) | `--runs v14_herb_s2_200ep_bacon --budget 16 --cap_factor 1.05` |
| `wsfourplh10` | 15,01 | SimGCD s1 (khoảng 10,4 USD) | `--runs v14_herb_s1_200ep_simgcd --budget 14 --cap_factor 1.0` |
| `wsthreeplh10` | 11,83 | SimGCD s2 (khoảng 10,4 USD) | `--runs v14_herb_s2_200ep_simgcd --budget 12 --cap_factor 0.9` |

- Hai tài khoản `hieuphanle04-four` và `wsfourplh10` chưa có Herbarium: chạy `prep --sets "herb"` rồi `drill --run v14_smoke_herb_s0_2ep_simgcd` trước. Hai tài khoản kia đã `DRILL PASS`, chạy `check` rồi `launch --detach` luôn.
- Xem lại số dư trước khi đẩy. Số dư thấp hơn chi phí ước tính của lượt đó thì không đẩy, báo lại. Không vượt 30 USD mỗi tài khoản trong tháng, không dùng `wstwoplh13`.

## A2. Modal: DINO và các nhóm còn lại (`modal_v14.py` bản 11:30)

| Nhóm | Lượt | Ước tính | Dữ liệu cần `prep` |
|---|---|---|---|
| 27, 28, 29 (DINO) | 6 lượt, mỗi lượt khoảng 2,8 USD | 17 USD | `"in100,c100,dino"` |
| 22 | 2 lượt, 2,2 và 2,4 USD | 4,6 USD | `"in100,c100"` |
| 26 | 2 lượt, mỗi lượt 4,0 USD | 8 USD | `"herb"` |

1. **Lập bảng số dư của mọi tài khoản Modal** (trừ `wstwoplh13`), đọc trên trang Usage của từng tài khoản. Bốn tài khoản ở mục A sau khi chạy Herbarium chỉ còn khoảng 13 USD, nên các lượt này phải dùng thêm tài khoản khác.
2. **Chia lượt:** xếp DINO trước, rồi 22, rồi 26. Một tài khoản chỉ nhận số lượt có tổng ước tính nhỏ hơn số dư trừ 1 USD. Có thể chia nhỏ hơn cả nhóm bằng `--runs`, ví dụ `--runs "v14_in100_s0_100ep_dino1,v14_c100ir100_s0_100ep_dino1"`. Không tài khoản nào vượt 30 USD trong tháng.
3. **Tài khoản đầu tiên chạy DINO** phải qua lượt thử (khoảng 0,3 USD), vì đường này chưa từng chạy trên GPU:

```powershell
modal run modal_v14.py::prep --sets "in100,c100,dino"
modal run modal_v14.py::drill --run v14_smoke_c100ir100_s0_2ep_dino1
modal run modal_v14.py::launch --kernels 27 --budget 6 --dry
modal run --detach modal_v14.py::launch --kernels 27 --budget 6
```

   Phải thấy `DRILL PASS` và `bb=dino_vitb16` trong log thì mới launch. Các tài khoản DINO sau chỉ cần `prep`, `check`, rồi `launch`. Nếu `DRILL FAIL` thì gửi `run.log`, và không đẩy DINO ở đâu cả, kể cả Kaggle, cho tới khi sửa xong.
4. Volume `bacon-storage` chưa có trên tài khoản nào thì tạo bằng `modal volume create bacon-storage` trước khi `prep`.
5. Hết tiền Modal thì lượt còn lại chuyển sang Kaggle đúng số kernel ở mục B. Mỗi lượt chỉ chạy ở một nơi, ghi bảng lượt nào ở đâu.

## B. Kaggle (quota tuần mới)

Kernel 22, 26, 27, 28, 29 chỉ dùng ở đây khi Modal không đủ tiền.

| Kernel | Nội dung | Ước tính |
|---|---|---|
| 22 | `simgcdslow` seed 2 trên ImageNet-100-LT và CIFAR-100-LT lệch 100 | 4 giờ |
| 23, 24, 25 | Cars, Aircraft, CUB: `slow` và `simgcdslow`, seed 0, 1, 2 | 5,2 giờ mỗi cái |
| 26 | Herbarium 50 epoch: `slow` và `simgcdslow`, seed 0 | 6,7 giờ |
| 27, 28, 29 | BaCon với **DINO ViT-B/16** (backbone của bài BaCon và LTL), ImageNet-100-LT và CIFAR-100-LT lệch 100, seed 0, 1, 2 | 4,7 giờ mỗi cái |
| v12 k6, k7, k8 | SelEx gốc trên Cars, Aircraft, CUB, 3 seed (trong thư mục `v12`) | theo `plan` của v12 |
| v13 k8, k9, k10 | SelEx gốc trên ImageNet-100-LT và Herbarium, chỉ đẩy khi lượt thử `v13` k1 đã đạt | theo `plan` của v13 |

Thứ tự: 23, 24, 25, rồi phần Modal không nhận, rồi SelEx. Mỗi tài khoản tối đa hai kernel, còn đủ quota cho giờ ước tính cộng 2 giờ, không dùng `tam15`, `tam21`. Kernel 27 đến 29 là lần đầu chạy DINO ViT-B/16 bằng gói này: đẩy 27 trước, thấy dòng `[DATA] DINO ViT-B/16 downloaded` và `bb=dino_vitb16` trong log hoặc kernel chạy quá 30 phút không lỗi thì đẩy 28, 29.

## C. Luật đặt trước khi có số

**L, chọn learning rate mà không nhìn nhãn Novel hay Test.** Lấy đặc trưng DINOv2 chưa train của ảnh Known **có nhãn** (`D_L`), đo 1-NN bỏ chính nó ra, trung bình theo lớp. Claude đã đo:

| ImageNet-100 | CUB | CIFAR-100 (IR 100) | Cars | Herbarium | Aircraft |
|---|---|---|---|---|---|
| 92,1 | 84,6 | 72,4 | 38,4 | 34,9 | 24,2 (đo bằng trung bình patch, không phải CLS) |

Luật: trên 60 thì backbone học chậm (× 0,1), dưới 60 thì giữ learning rate của tác giả. Ngưỡng 60 được chọn khi đã biết ImageNet, CIFAR-100 (chậm tốt hơn) và một lượt cũ trên Aircraft (chậm kém hơn), nên **CUB, Cars, Herbarium mới là phép thử thật**. Dự báo: CUB chậm tốt hơn; Cars và Herbarium chậm kém hơn. Đo bằng MNG, trung bình `Test All` và `D_U All`, trung bình hai host.

- Đúng cả ba: luật vào phần phương pháp; CUB dùng bản chậm, Cars, Aircraft, Herbarium giữ nguyên.
- Sai một tập trở lên: không viết luật này. Bảng chính dùng learning rate của tác giả ở mọi tập nhỏ và Herbarium; bản chậm trên ImageNet-100-LT và CIFAR-100-LT được ghi là một lựa chọn cho DINOv2; báo cả hai learning rate cho **mọi** tập.

**H, Herbarium.** Báo trung bình và độ lệch chuẩn 3 seed, theo ảnh và theo lớp, cả MNG lẫn MNG-. MNG dùng thêm một giả định (số ảnh Known chưa nhãn xấp xỉ số ảnh có nhãn), các bài kia không dùng. Vì vậy:
- viết "vượt RLCD 60,2" chỉ khi trung bình 3 seed của MNG trên 60,2, và phải nói rõ giả định này ngay cạnh;
- viết "vượt cả khi không cần giả định" chỉ khi trung bình của MNG- cũng trên 60,2.

**D, so với số công bố của BaCon và LTL** (DINO ViT-B/16): chỉ dùng nhóm 27 đến 29. Số DINOv2 không đặt cạnh số DINO rồi gọi là "vượt". Kết quả ra sao cũng báo.

Bản nào kém cũng báo, không chạy thêm seed để thay.

## E. Chấm điểm và đánh giá thành phần vòng 2 (một lần, sau khi tải hết đặc trưng về)

```powershell
cd D:\gcd-hosts\Ke_hoach_y_tuong_1_2\v14
$py = "D:\gcd-hosts\venv-hosts\Scripts\python.exe"
& $py -X utf8 score_mng.py
& $py -X utf8 ablate_mng.py --jobs 2
```

Cho báo cáo ngắn chỉ chạy `score_mng.py`. `ablate_mng.py` chỉ chạy một lần ở mốc 18:00, hoặc sớm hơn nếu ưu tiên 1 và 2 đã về đủ. Cách đọc và nội dung mục "Vòng 2" nằm trong `yeu_cau_agent_thanh_phan_2.md`.

## F. Báo cáo `bao_cao_buoc15.md`

1. Bảng Herbarium 200 epoch, 3 seed, trung bình ± độ lệch chuẩn: HEAD, RAW+KM, SSKM, RAW+CW, MNG-, MNG; All, Old, New theo ảnh; All, Few, uFew theo lớp.
2. Bảng L: chậm trừ thường trên từng tập, từng host, từng seed, và kết luận đúng hay sai ở từng dự báo.
3. Bảng D: BaCon DINO, `RAW+KM` và MNG trên Test, cạnh 83,7 / 88,4 (ImageNet-100-LT) và 67,2 / 74,4 (CIFAR-100-LT).
4. SelEx trên các tập còn thiếu. Ghi HEAD của SelEx là "-", không phải 1,0.
5. `N→K`, `N→N'`, tỷ trọng trên tổng lỗi, `starved` cho RAW+KM, RAW+CW, MNG trên các host của bảng chính.
6. Tiền Modal đã dùng, kernel nào ở tài khoản nào.
7. **Ý kiến của agent**: chỗ nào trong luật L, H, D còn dễ dãi, số nào khả nghi, và nên viết điều gì dè dặt hơn.
