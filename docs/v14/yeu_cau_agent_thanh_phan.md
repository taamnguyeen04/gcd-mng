# Yêu cầu: đánh giá từng thành phần của MNG (26/12)

Mục đích: bảng ablation cho bài báo, trả lời câu "mỗi thành phần của ProtoTail giúp được bao nhiêu". Không train, chạy trên `final_features.npz` đã có. Script tự dùng RTX 4050 cho k-means và tìm láng giềng; bước nhập nhóm luôn chạy trên CPU. Làm song song với bước 15 được, không cần chờ.

**Không sửa `mng_group.py`.** Script `ablate_mng.py` chỉ bật tắt từng phần, và tự dừng nếu bản đầy đủ không khớp y hệt bản khóa.

## Các phần được đo

| Tên trong bảng | Ý nghĩa | Bỏ đi thì thay bằng gì |
|---|---|---|
| Multi-Prototype | 5C prototype nhỏ | C prototype |
| Pseudo Known/Novel (OOD bên trong) | mỗi lớp Known có một mỏ neo từ ảnh có nhãn, hai mỏ neo không được nhập làm một | không có mỏ neo, nhóm mù rồi ghép bằng Hungarian |
| Tail-Aware | mỗi lớp Known chỉ nhận tối đa 1,5 lần số ảnh dự kiến + 5 | không giới hạn (là MNG-) |
| common neighbours | chọn cặp để nhập theo láng giềng chung | chọn cặp có tâm gần nhau nhất |
| ratio to the smaller side | chia số liên kết cho bên nhỏ hơn | không chia |

Luật đọc kết quả nằm ở đầu file `ablate_mng.py`, chốt trước khi có con số nào. Không đổi luật sau khi xem kết quả.

## Lệnh chạy

```powershell
cd D:\gcd-hosts\Ke_hoach_y_tuong_1_2\v14
$py = "D:\gcd-hosts\venv-hosts\Scripts\python.exe"
& $py -X utf8 ablate_mng.py --list
& $py -X utf8 ablate_mng.py --only v10_air_s3   # một lượt thử trên GPU
& $py -X utf8 ablate_mng.py --jobs 2
```

- `--list` phải tìm thấy ít nhất: ImageNet-100-LT và CIFAR-100-LT (IR 100) với BaCon slow, SimGCD slow, BaCon, SimGCD; Herbarium; CIFAR-100-LT (IR 50); Cars, Aircraft, CUB. Thiếu lượt nào thì ghi tên lượt đó vào báo cáo.
- Mỗi dòng kết quả phải ghi `cuda`, ví dụ `[0.3 min, cuda]`. Nếu ghi `cpu` thì Python đó không thấy GPU: kiểm lại đúng `venv-hosts` chưa.
- Nhánh GPU mới được thử giả lập, chưa chạy trên GPU thật. Lượt thử trên Aircraft phải ra `D_U` gần: k-means 44,3; +multi 43,5; +known 47,5; +tail 47,8 (lệch dưới 1 điểm là được). Nếu lỗi hoặc hết VRAM thì thêm `--device cpu`.
- Chỉ dùng CPU (máy của Claude, 4 nhân) thì mỗi lượt mất 0,5 đến 2 phút, riêng Herbarium khoảng 7 phút.
- Dừng giữa chừng được: chạy lại đúng lệnh đó thì nó làm tiếp. Máy thiếu RAM thì dùng `--jobs 1`.
- Kết quả nằm ở `report_ablation\report_ablation.md` và `report_ablation\ablation_scores.csv`.
- Dòng cuối `[CHECK]` so với `report_mng\scores_cache.csv`. Nếu hiện `LOOK AT THIS` thì dừng và báo.
- Khi các lượt mới của bước 15 về (Herbarium seed 1, 2; SimGCD slow seed 2; slow trên Cars, Aircraft, CUB, Herbarium), chạy lại đúng lệnh trên. Nó chỉ tính thêm lượt mới.

## Báo cáo: `bao_cao_thanh_phan.md`

1. Bốn bảng `Build-up` và `Take one part out` (D_U và Test), bảng `Verdict`, bảng `What a part changes`. Chép nguyên, kể cả chỗ kém.
2. So với kết quả thử của Claude ở `ablation_26_12\report_ablation_thu.md` (16 lượt, chỉ host BaCon). Tập nào lệch quá 1 điểm thì nêu.
3. Kiểm lại hai nhận xét dưới đây trên **mọi host**, không chỉ BaCon. Đếm số cặp (tập, host) đúng và sai:
   - Multi-Prototype làm giảm `starved` trên D_U.
   - Tail-Aware làm giảm `N->K` trên D_U, nhưng làm `uFew` trên D_U thấp đi.
4. **Ý kiến của agent**: (a) bảng nào nên vào bài chính, bảng nào vào phụ lục; (b) tên "Tail-Aware" có đúng với việc phần này thật sự làm không, hay nên gọi khác; (c) người phản biện sẽ hỏi gì về bảng này; (d) có lỗi hay chỗ nào đáng ngờ trong script không.

Không đề xuất đổi tham số của MNG. Bảng này để giải thích phương pháp, không để chỉnh phương pháp.
