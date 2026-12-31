# Suite 13: tiêu chí ghi TRƯỚC khi chạy (ghi lúc 31/12/2026, trước khi trích đặc trưng)

Mục đích: kiểm chứng độc lập hệ số 2 trong e^{2s}. Công thức e^{2s} từng được chỉnh sau khi xem lượt quét IR của Suite 3, nên Suite 12A chỉ giải thích lựa chọn, không phải kiểm chứng độc lập.

Ba tổ hợp (host chưa dùng khi chỉnh công thức), trích đặc trưng tập train đầy đủ từ checkpoint có sẵn:
1. SimGCD IN100: e6b_in100_s0_simgcd/last.pt
2. SimGCD C100: e6b_c100_s0_simgcd/last.pt
3. RLCD IN100 với DINO: runs_rlcd/rlcd_in100_s0_200ep_dino1_dlr/last.pt

Loại trừ: runs_rlcd/_transfer/rlcd_in100_s0_100ep_dinov2/last.pt (log dừng ở epoch 55/100).
Nếu một checkpoint không nạp được: bỏ, ghi lý do, không train lại.

Thiết kế: quét IR 1, 10, 50, 100, 200; 3 seed; cùng cách lấy mẫu như Suite 3 (extract_and_run_e3.py, D_L cân bằng, D_U lệch).
Phương pháp: hệ số của s trong {0, 1, 2, 3} (offset 5, sàn 1,5, không kẹp trần 10; hệ số 0 = 1,5x không kẹp), MNG^-, GANC, GANC+R, AvgLink+R.
Ghi thêm (chỉ để giải thích, không dùng trong thuật toán): tỷ lệ neo Known có số ảnh thật trong D_U vượt trần R_a, theo từng hệ số.

## Tiêu chí xác nhận (cố định trước khi chạy)
Hệ số 2 được coi là XÁC NHẬN nếu đồng thời:
(a) trung bình All trên D_U của IR >= 10 (IR 10, 50, 100, 200) của hệ số 2 cao hơn hệ số 1 ở CẢ 3 tổ hợp;
(b) trung bình đó của hệ số 2 không thấp hơn MNG^- quá 0,5 điểm, ở từng tổ hợp.
Đạt hay không đều báo cáo. Mặc định không đổi dù kết quả ra sao.
