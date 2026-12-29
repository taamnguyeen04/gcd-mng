# Đánh giá thành phần, vòng 2 (26/12, 11:20)

Vòng 1 (60 lượt) đạt. Claude đã tính lại từ `ablation_scores.csv`: các số đếm 16/20, 18/20, 16/20 đều đúng. Cảnh báo `[CHECK]` 1,038 bỏ qua được (GPU làm tròn khác CPU, trung bình lệch 0,05).

## Ý kiến của agent được nhận

1. **Tên Tail-Aware.** Agent đúng. Trong `mng_group.py` (bước 3), Tail-Aware vốn là phép chia cho bên nhỏ hơn (`ratio`), còn giới hạn chỗ chứa nằm trong Pseudo Known/Novel (bước 4). Lỗi là do Claude đặt nhầm nhãn trong `ablate_mng.py`. Bản mới đã sửa nhãn. Thuật toán không đổi.
2. **`-neighbours` bỏ hai thứ cùng lúc.** Agent đúng. Bản mới có thêm cách `-shared`: giữ nguyên phép chia, chỉ bỏ trọng số láng giềng chung (mỗi liên kết tính 1).
3. **Bảng vào bài chính và phụ lục:** theo đề xuất của agent.

## Ý kiến cần sửa

- Câu trả lời mẫu cho phản biện số 1 ("giữ common neighbours vì nó cứu Herbarium +9,1, CUB +9,4") **không dùng được**. Phần lớn mức tụt đó là do mất phép chia. Claude thử `-shared` trên 16 lượt BaCon: trọng số láng giềng chung chỉ đổi `All` từ -0,9 đến +1,5. Vì vậy bài chỉ coi nó là chi tiết cài đặt, không phải đóng góp.
- Không viết phần nào "cứu lớp Novel hiếm trên D_U". Chỉ viết phần nào làm giảm đói tâm, kèm số.

## Việc cần làm: chạy MỘT lần, khi đặc trưng của bước 15 đã về đủ

```powershell
cd D:\gcd-hosts\Ke_hoach_y_tuong_1_2\v14
$py = "D:\gcd-hosts\venv-hosts\Scripts\python.exe"
& $py -X utf8 score_mng.py
& $py -X utf8 ablate_mng.py --jobs 2
```

- Kết quả vào thư mục mới `report_ablation2`, tính lại từ đầu để mọi cách trong cùng một lượt dùng chung một lần k-means. Giữ nguyên `report_ablation` cũ.
- Khoảng 25 đến 30 phút cho 60 lượt cũ, cộng các lượt mới.
- Không chạy trước khi bước 15 xong, để khỏi chạy hai lần. Nếu đến 18:00 ngày 27/12 vẫn thiếu lượt nào thì cứ chạy với những gì đang có và ghi rõ lượt thiếu.

## Báo cáo

Viết thêm mục "Vòng 2" vào `bao_cao_thanh_phan.md`:
1. Bảng `Verdict`, hai bảng `Take one part out` (D_U và Test), bảng `What a part changes`.
2. Đếm trên mọi cặp (tập, host): Tail-Aware (`-ratio`) làm giảm `starved` ở bao nhiêu cặp, tăng `New` ở bao nhiêu cặp, tăng `uFew` ở bao nhiêu cặp, tách riêng D_U và Test. Vòng 1 là 17/20, 18/20, 15/20 trên D_U và 16/16 cả ba trên Test.
3. Herbarium: báo cả bản 50 epoch và bản 200 epoch, 3 seed.
4. Ý kiến của agent về kết quả `-shared` và về câu chữ mô tả từng phần.
