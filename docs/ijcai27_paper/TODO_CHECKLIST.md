# Danh sach cac cho TODO con trong trong bo LaTeX IJCAI-27


### 1. `main.tex:36`
- TODO (Tiêu đề bài --- tiêu đề hiện tại do AI đặt nháp, tác giả cần tự viết lại trước khi nộp):
- **Visible marker** (`main.tex:37`): `\title{[TODO: Author Title] Volume-Normalized Mutual-Neighbour Grouping with Dispersion-Adaptive Anchor Rooms for Long-Tail GCD}`

### 2. `main.tex:50`
- TODO (Tóm tắt, tối đa 200 từ --- hạn nộp 18:59 ngày 05/01):
  - Nguồn duy nhất: PHIEU_DU_KIEN.md (Mục 0 quy ước tên, Mục 1.1--1.8, Mục 2 Không được viết, Mục 3 Phải nói thẳng).
  - Quy ước tên: tên trơn (GANC, GDL, AvgLink, Sparse-AvgLink, GCA-Agg) = KHÔNG room; thêm +R (GANC+R, ...) = CÓ room R_a.
  - 3 trọng tâm theo thứ tự chốt:
  (1) Cổng room hai lượt tự ước lượng và tự nới theo độ phân tán e^{2s} cho neo Known: cắm được vào 6/6 luật gộp, tăng All (+1.02 đến +2.03 pp D_U; +1.22 đến +2.28 pp Test quy nạp) trên 6/6 tập D_U và 5/5 tập Test, và tăng New_kp (+4.7 đến +8.5 pp).
  (2) MNG-2p-s: hạng trung bình tốt nhất (1.71/13 D_U; 1.45/13 Test), thắng tốt nhất trong 11 baseline không room ở 18/24 D_U (+1.11 pp) và 16/20 Test (+1.41 pp), hơn HEAD của host 18/18 D_U (+11.4 pp) và 15/15 Test (+9.0 pp). Luật MNG hơn GANC+R khi D_U lệch mạnh (16/16 ô IR>=10, +4.0 pp; phần hơn là của luật gộp, room chỉ mở để không hỏng) và hơn GANC trên DINOv2 đóng băng (+2.3 pp không room), nhưng hòa GANC trên D_U thường khi không có room.
  (3) Bộ đánh giá: 12 baseline, 4 host (BaCon, SimGCD, SelEx, RLCD), 2 backbone (DINOv2, DINO), 6 tập dữ liệu, cả 2 cách chấm Hungarian và Keep-Known, chạy trong 0.95--12.19 giây không cần train lại.
  - TUYỆT ĐỐI KHÔNG đưa các câu bị bác ở Mục 2 (không 19/24 best-of-all, không W_aa +9.4, không 12x nhanh hơn, không cú sốc epoch 1, không gọi 4 host là 4 backbone, không gọi D_U là transductive splits).
- **Visible marker** (`main.tex:58`): `\textbf{[TODO: Abstract ($\le 200$ words; see checklist in \texttt{main.tex} and \texttt{PHIEU\_DU\_KIEN.md}).]}`

### 3. `main.tex:69`
- TODO (Tuyên bố đạo đức, 4-6 dòng):
  - Dữ liệu đều là bộ benchmark ảnh công khai (IN100, C100, Herb19, Cars, Aircraft, CUB), không dữ liệu cá nhân.
  - Lưu ý trung thực: cải thiện trung bình theo lớp nhưng hiệu quả trên lớp hiếm Novel (uFew) và Micro All ở một số chế độ (như Herbarium SimGCD/RLCD 200e) còn hạn chế, cần kiểm toán trước khi triển khai thực tế.
- **Visible marker** (`main.tex:72`): `\textbf{[TODO: Ethical Statement (4--6 lines).]}`

### 4. `main.tex:75`
- TODO (Tuyên bố sử dụng AI theo quy định IJCAI 2027, 5-8 dòng):
  - Đối chiếu chi tiết trong AI_USAGE.md để viết đúng sự thật những việc AI hỗ trợ (viết script đánh giá/vẽ hình/sinh bảng, kiểm tra số liệu, soạn phiếu dữ kiện và khung ghi chú, chỉnh sửa câu chữ sau khi tác giả tự viết), đồng thời nhớ gắn nhãn tại chỗ ở Mục 4.1, chú thích hình và chỗ nhắc tới mã nguồn.
- **Visible marker** (`main.tex:77`): `\textbf{[TODO: Use of AI (cross-check \texttt{AI\_USAGE.md}).]}`

### 5. `sections/01_introduction.tex:4`
- TODO (Mục 1 --- Introduction, gợi ý ~0.8--0.9 trang, 3-4 đoạn + danh sách 3 đóng góp):
  - Quy ước tên: tên trơn (GANC, GDL, AvgLink, ...) = KHÔNG room; thêm +R = CÓ room R_a.
  - Đoạn 1 (Bài toán & nút cổ chai hậu xử lý): Giới thiệu GCD dài đuôi \cite{vaze2022gcd,wen2023simgcd,bacon2023dagcd,liu2025rlcd}. Nêu uniform effect của k-means/SSKM \cite{xiong2009kmeans} và sự sụp đổ của đầu phân loại tuyến tính (HEAD): gom lại đặc trưng sẵn có bằng MNG-2p-s hơn chính HEAD của host 18/18 hàng D_U (+11.4 pp) và 15/15 hàng Test quy nạp (+9.0 pp) (PHIEU_DU_KIEN Mục 1.4).
  - Đoạn 2 (Vấn đề neo Known & giới hạn các phương pháp gộp): Giữ neo Known tránh gộp hai lớp đã biết nhưng neo dễ nuốt cụm Novel; trần cố định 50/50 sụp đổ khi D_U và D_L lệch tỷ lệ hoặc lệch hình dạng (Hình \ref{fig:stress}).
  - Đoạn 3 (Tóm tắt & 3 đóng góp theo thứ tự chốt):
  1) Cổng room hai lượt thích nghi độ phân tán e^{2s} cho neo Known: tự ước lượng từ Pass 1 không đọc nhãn D_U/Test lúc suy luận, tự nới khi lệch phân bố, cắm được vào cả 6 luật gộp (Bảng \ref{tab:room_plugin}, 6/6 tập D_U & 5/5 tập Test, tăng mạnh New_kp +4.7 đến +8.5 pp).
  2) MNG-2p-s: hạng trung bình tốt nhất (1.71/13 D_U; 1.45/13 Test), thắng tốt nhất trong 11 baseline không room 18/24 D_U (+1.11 pp) và 16/20 Test (+1.41 pp). Nói thẳng: luật MNG hơn GANC+R khi D_U lệch mạnh (16/16 ô IR>=10, +4.0 pp; phần hơn đến từ luật gộp chứ không phải room) và hơn GANC trên DINOv2 đóng băng (+2.3 pp không room), còn trên D_U thường khi không room thì ngang GANC (57.68 vs 57.58).
  3) Bộ đánh giá so sánh rộng & trung thực: 12 baseline, 4 host (BaCon, SimGCD, SelEx, RLCD), 2 backbone (DINOv2, DINO), 6 benchmark, hai cách chấm Hungarian và Keep-Known, báo cáo rõ các trường hợp yếu/đánh đổi.
  - Chú ý Mục 2 PHIEU_DU_KIEN: KHÔNG dùng assumption-free/completely/load-bearing; KHÔNG đưa cú sốc epoch 1.
- **Visible marker** (`sections/01_introduction.tex:13`): `\noindent\textbf{[TODO --- Section 1 (Introduction, $\sim 0.8$ page): see bullet checklist in \texttt{sections/01\_introduction.tex} and \te`

### 6. `sections/02_related_work.tex:4`
- TODO (Mục 2 --- Related Work, gợi ý ~0.45--0.55 trang, 3 đoạn ngắn):
  - Đoạn 1 (GCD & Long-Tail GCD):
  + Nền tảng GCD: \cite{vaze2022gcd,wen2023simgcd,zhang2023promptcal,rastegar2023infosieve,rastegar2024selex,hao2024cipr,wang2024sptnet,choi2024cms}.
  + Long-Tail GCD (chủ yếu pha huấn luyện): \cite{bacon2023dagcd,li2024ltgcd,hoang2025ltl,zhao2025ltgcd,liu2025rlcd}. Khác biệt: MNG là lớp hậu xử lý cắm trực tiếp lên đặc trưng của mọi host hoặc DINO/DINOv2 đóng băng \cite{caron2021dino,oquab2024dinov2}.
  + Ước lượng số lớp chưa biết: SEE-K \cite{yan2026seek}; nêu rõ MNG giả sử biết trước C (giới hạn).
  - Đoạn 2 (Gom cụm đồ thị & phân cấp gần nhất):
  + Normalized Cut \cite{shi2000ncut} & GANC \cite{tabatabaei2012ganc} (Pattern Recognition 2012, vol. 45, no. 2, pp. 831-843): thể tích vốn đã gồm liên kết nội bộ W_{aa} (KHÔNG nhận W_{aa} là ý tưởng mới!). GANC tối đa hóa Delta-NAssoc, còn MNG dùng W_{ab}/min(vol(a), vol(b)).
  + Graph Degree Linkage (GDL) \cite{zhang2012gdl}: đồ thị k-NN có hướng, triệt liên kết một chiều bằng W_{ab}W_{ba}/(|a||b|) mà không dùng W_{aa}.
  + FINCH \cite{sarfraz2019finch}; Ward \cite{ward1963hierarchical} & Cap-Ward (giảm phạt cỡ cụm chứ không chặn trần cứng N/C; công thức đầy đủ ở Phụ lục).
  + GCA \cite{otholt2024gca}: GCA gốc CÓ HUẤN LUYỆN (phân cụm mịn kiểu SCAN rồi học đầu gộp cụm trên ViT), dùng số cạnh thô + nhãn Known, và chỉ thử trên dữ liệu cân bằng. Trong bài ta đánh giá phép gộp kiểu GCA (GCA-Agg) trên cùng 5C micro.
  - Đoạn 3 (Vị trí của bài): tách rõ hai phần (khung gộp 5C + đồ thị thưa và cổng room hai lượt thích nghi độ phân tán) và kiểm chứng độc lập trên cả 6 luật gộp.
- **Visible marker** (`sections/02_related_work.tex:15`): `\noindent\textbf{[TODO --- Section 2 (Related Work, $\sim 0.5$ page): see bullet checklist and citation keys in \texttt{sections/02\_related`

### 7. `sections/03_method.tex:4`
- TODO (Mở đầu Mục 3 --- Problem Setup, 4-6 dòng):
  - Giới thiệu ký hiệu D_L = {(x_i, y_i)}_{i=1}^{N_L} (K lớp Known), X_U = {x_j}_{j=1}^N (C tổng số lớp), vector chuẩn hóa L2.
  - Nói rõ lúc chạy suy luận không đọc nhãn D_U/Test (và dẫn Mục 4.1 về việc chọn 4 hằng số trên tập phát triển và chỉnh công thức room hậu nghiệm). Dẫn Hình \ref{fig:arch} và Thuật toán \ref{alg:mng}.
- **Visible marker** (`sections/03_method.tex:7`): `\noindent\textbf{[TODO --- Section 3 intro (Problem Setup, 4--6 lines): define $D_L, X_U, K, C$, reference Fig.~\ref{fig:arch} and Alg.~\ref`

### 8. `sections/03_method.tex:12`
- TODO (Chú thích Hình 1, 3-4 dòng + gắn nhãn AI hỗ trợ vẽ hình theo quy định IJCAI):
  - Mô tả 4 bước (5C micro + K neo -> đồ thị mutual k-NN Jaccard W giữ W_{aa} -> Pass 1 MNG^- ước lượng r_hat, s -> Pass 2 MNG-2p-s với trần R_a và quy tắc quay về MNG^- khi |A_val|<5 -> cắt cây & gán cosin), nhấn mạnh cổng room cắm được cho 6 luật (Bảng 2).
  - Nhắc quy định IJCAI (C2): ghi nhãn ngắn tại chỗ cho phần hình vẽ có hỗ trợ script AI.
- **Visible marker** (`sections/03_method.tex:15`): `\caption{\textbf{[TODO: Figure 1 caption --- overview of MNG-2p-s and the plug-in room gate; include in-place AI-assistance note for figure `

### 9. `sections/03_method.tex:22`
- TODO (Mục 3.1, ~10-12 dòng giải thích các công thức (1)-(5) bên dưới):
  - Khởi tạo M = K + M_U nút trên X_A = [X_L; X_U], M_U = min(N, 5C) micro-prototype từ greedy cosine k-means và K neo Known từ D_L.
  - Đồ thị k-NN hai chiều M_mut = A \odot A^\top, B = A + I, trọng số Jaccard (3), ma trận kề nút W = Q^\top w Q với ma trận chỉ thị Q \in {0,1}^{(N_L+N) x M}.
  - Thể tích vol(a) (4) bao gồm W_{aa}, cập nhật cộng dồn vol(a) <- vol(a) + vol(b). NHẮC: KHÔNG nhận W_{aa} là ý tưởng mới (Normalized Cut / GANC vốn dùng); chỉ giải thích vai trò tránh cạnh đi ra duy nhất có tỷ số bằng 1 và dẫn Bảng \ref{tab:ablation}.
  - Điểm gộp MNG s(a,b) (5) so với các luật khác trên cùng đồ thị (GANC, GDL, Sparse-AvgLink, GCA-Agg; công thức đầy đủ ở Phụ lục).
- **Visible marker** (`sections/03_method.tex:27`): `\noindent\textbf{[TODO --- Section 3.1 prose explaining Eqs.~(1)--(5).]}`

### 10. `sections/03_method.tex:37`
- TODO (Tác giả viết lại câu nối giữa Eq. (3) và Eq. (4) định nghĩa B = A + I, M_mut = A \odot A^\top, Q \in {0,1}^{(N_L+N)xM}, W = Q^\top w Q):
- **Visible marker** (`sections/03_method.tex:38`): `\noindent\textbf{[TODO: Define $B = A + I$, $M_{\mathrm{mut}} = A \odot A^\top$, $Q \in \{0,1\}^{(N_L+N)\times M}$, and $W = Q^\top w Q$.]}`

### 11. `sections/03_method.tex:51`
- TODO (Mục 3.2, ~14-18 dòng giải thích rõ các công thức (6)-(9) và chi tiết kỹ thuật):
  - Hai ràng buộc khi gộp heap: (1) Anchor Lock cấm gộp a<K với b<K; (2) Anchor Room chặn gộp neo a<K với nút tự do b>=K nếu size(a) + size(b) - n_{L,a} > R_a.
  - Ước lượng 2 lượt (6)-(9): Pass 1 chạy MNG^- (R_a = +\infty, dùng chung fallback/cắt cây/gán tâm gần nhất như Pass 2) -> \hat{y}^{(1)}. Nếu |A_val| < 5 (A_val = {a<K: n_{L,a}>=3}) trả về luôn Pass 1. Ngược lại tính r_a, \hat{r} không kẹp trần 10, s = 1.4826 MAD(log r_a), R_a = \hat{r} n_{L,a} max(1.5, e^{2s}) + 5.
  - Giải thích rõ 3 chi tiết Phản biện 2 hỏi:
  (i) Dự phòng cosin (fallback) khi heap cạn mà nhóm tự do >= m_min vẫn > C-K: KHÔNG kiểm tra room R_a, chỉ giữ Anchor Lock.
  (ii) Cắt cây tại bước cuối có >= C-K nhóm tự do hợp lệ (>= m_min); nếu không đạt thì bước cuối tại cực đại số nhóm tự do.
  (iii) Gán lại tâm cosin cuối cùng KHÔNG áp trần R_a; kiểm toán ở Bảng S11 cho thấy chỉ 3.3% neo vượt R_a và All tăng +1.53 pp.
  - Nhấn mạnh cổng room cắm được vào 6 luật gộp khác nhau (Bảng \ref{tab:room_plugin} & Bảng S7).
- **Visible marker** (`sections/03_method.tex:59`): `\noindent\textbf{[TODO --- Section 3.2 prose explaining Eqs.~(6)--(9), fallback/cut/reassignment rules, and plug-in room gate.]}`

### 12. `sections/03_method.tex:76`
- TODO (Thuật toán 1 --- tác giả tự viết lại chú thích và lời từng bước 1--9, giữ đúng logic công thức (1)--(9)):
  - Input: (X_L, Y_L), X_U, K, C; Output: \hat{y}, P.
  - Bước 1: tính k, m_min (1)-(2); gom min(N, 5C) micro + K neo D_L.
  - Bước 2: dựng đồ thị W (3) và vol(a) gồm W_{aa} (4).
  - Bước 3: Pass 1 (MNG^-) với R_a = +\infty (khóa neo, fallback cosin không kiểm room, cắt cây, gán cosin) -> (\hat{y}^{(1)}, P^{(1)}).
  - Bước 4: tính A_val (6); nếu |A_val| < 5 trả về (\hat{y}^{(1)}, P^{(1)}).
  - Bước 5: tính \hat{r}, s, R_a (7)-(9).
  - Bước 6: Pass 2 chạy lại heap merge trên W đã lưu, chặn gộp neo a<K khi size(a)+size(b)-n_{L,a} > R_a.
  - Bước 7: fallback gộp cặp tâm cosin gần nhất (cấm neo-neo, không kiểm room) khi nhóm tự do >= m_min còn > C-K.
  - Bước 8: cắt cây tại bước cuối còn >= C-K nhóm tự do hợp lệ (hoặc cực đại); chuẩn hóa L2 tâm P.
  - Bước 9: trả về \hat{y}_i = argmax_g <x_i, P_g> và P.
- **Visible marker** (`sections/03_method.tex:88`): `\caption{[TODO: Algorithm 1 caption --- Dispersion-Adaptive Two-Pass MNG (\texttt{MNG-2p-s})]}`
- **Visible marker** (`sections/03_method.tex:92`): `\STATE [TODO: Eqs.~(1)--(2), $\min(N,5C)$ micros + $K$ anchors]`
- **Visible marker** (`sections/03_method.tex:93`): `\STATE [TODO: Build $W$ via Eq.~\eqref{eq:jaccard}; $\mathrm{vol}(a)$ via Eq.~\eqref{eq:vol}]`
- **Visible marker** (`sections/03_method.tex:94`): `\STATE [TODO: Pass 1 ($\mathrm{MNG}^-$, $R_a{=}+\infty$) $\to (\hat{y}^{(1)}, P^{(1)})$]`
- **Visible marker** (`sections/03_method.tex:95`): `\STATE [TODO: Eq.~\eqref{eq:ra}; if $|A_{\mathrm{val}}| < 5$ return $(\hat{y}^{(1)}, P^{(1)})$]`
- **Visible marker** (`sections/03_method.tex:96`): `\STATE [TODO: Compute $\hat{r}, s, R_a$ via Eqs.~\eqref{eq:rhat}--\eqref{eq:room_s}]`
- **Visible marker** (`sections/03_method.tex:97`): `\STATE [TODO: Pass 2 heap merge on $W$ with room check $R_a$]`
- **Visible marker** (`sections/03_method.tex:98`): `\STATE [TODO: Cosine fallback while free groups $> C{-}K$ (no room check)]`
- **Visible marker** (`sections/03_method.tex:99`): `\STATE [TODO: Tree cut at last step with $\ge C{-}K$ free groups; unit centres $P$]`

### 13. `sections/04_experiments.tex:7`
- TODO (Mục 4.1 --- Setup, gợi ý ~0.45--0.50 trang):
  - 6 benchmark (PHIEU_DU_KIEN Mục 0.1 & Bảng S13 --- số thật đo từ D_L + D_U):
  + IN100-LT: K=50, C=100, max 1280, min 6, IR thật = 213.3 (không viết IR 100!).
  + C100-LT: K=80, C=100, max 450, min 4, tên thường gọi IR 100 (IR thật = 112.5).
  + Herbarium 19: K=341, C=683, max 646, min 14, IR thật = 46.1 (dài đuôi tự nhiên, không có Test tách riêng).
  + Cars (K=98, C=196, 40/4, IR 10.0), Aircraft (K=50, C=100, 66/7, IR 9.4), CUB (K=100, C=200, 29/3, IR 9.7).
  - 4 host (BaCon, SimGCD, SelEx, RLCD) trên 2 backbone (DINOv2 chính; DINO ViT-B/16 ở Bảng \ref{tab:dino_trans}).
  + Nói rõ số epoch không đồng đều (Bảng S13): BaCon/SimGCD/RLCD 100e; SelEx 20e (IN100, C100) hoặc 50e (Cars, Air, CUB, Herb). Riêng Herbarium trong Bảng 1: BaCon/SimGCD/SelEx 50e, RLCD 200e (bản 200e của BaCon & SimGCD ở Bảng \ref{tab:herb200}).
  + Số seed: BaCon trên Cars/Air/CUB có 5 seed train; 21 hàng còn lại 3 seed train (tổng 78 lượt train D_U, 66 lượt Test; mỗi lượt trung bình 3 seed gom cụm). Lưu ý rlcd_cars seed 0 có mất ổn định loss sớm (vẫn giữ nguyên, xem Bảng S14).
  - Giao thức đánh giá & quy ước tên:
  + Tên trơn (AvgLink, Sparse-AvgLink, GDL, GCA-Agg, GANC) = KHÔNG room; gắn thêm +R = CÓ room R_a của MNG-2p-s.
  + Strictly inductive Test: mọi phương pháp khớp 100% trên D_U rồi gán cosin gần nhất sang Test.
  + Hai cách chấm: Hungarian (All, Old, New) và Keep-Known (All_kp, Old_kp, New_kp; n/a cho k-means, CW-2C, CW-5C, FINCH). Báo cả Macro và Micro.
  + SelEx HEAD = n/a (không có đầu phân loại tuyến tính, file đặc trưng lưu logits toàn 0); trung bình HEAD tính trên 18 hàng D_U / 15 hàng Test.
  - Trung thực về siêu tham số & thống kê: 4 hằng số gốc chọn trên 7 lượt phát triển (4 hàng dev = BaCon trên C100/Cars/Air/CUB), công thức room e^{2s} chỉnh hậu nghiệm sau khi xem kết quả quét IR & 17.5x; lưu ý p-value Wilcoxon trên 24/20 hàng không độc lập tuyệt đối nên luôn đọc kèm kết quả theo từng tập (6/6 D_U, 5/5 Test).
  - Nhắc quy định IJCAI (C2): gắn nhãn tại chỗ cho phần mã đánh giá/phân tích thống kê có AI hỗ trợ (kèm dẫn mục Use of AI và Phụ lục).
- **Visible marker** (`sections/04_experiments.tex:23`): `\noindent\textbf{[TODO --- Section 4.1 (Setup, Protocol \& in-place AI-assistance disclosure for evaluation/analysis scripts, $\sim 0.45$ pa`

### 14. `sections/04_experiments.tex:30`
- TODO (Mục 4.2 --- Kết quả chính Bảng 1, gợi ý ~0.65 trang):
  - Dữ kiện Bảng \ref{tab:main_du_test} (PHIEU_DU_KIEN Mục 1.3 & 1.4):
  + So với 11 baseline không room (Nhóm A): MNG-2p-s thắng 18/24 D_U (+1.11 pp, held-out 14/20) và 16/20 Test quy nạp (+1.41 pp, held-out 13/16). Ở mức từng lượt train (Bảng S14): thắng GANC không room 64/78 lượt D_U (+1.48 +- 1.92) và 62/66 lượt Test (+1.65 +- 1.85).
  + So với HEAD của host (18/15 hàng thật): thắng 18/18 D_U (+11.36 pp) và 15/15 Test (+8.99 pp); theo ảnh thắng 16/18 D_U (+6.87 pp; thua Air SimGCD -0.5 và Herb RLCD -6.5) và 15/15 Test (+8.97 pp).
  + Hạng trung bình trên 13 phương pháp (Bảng S2 & S4): MNG-2p-s đứng #1 (1.71 D_U; 1.45 Test; 1.40 Micro Test; 1.29/9 & 1.20/9 Keep-Known ở Bảng S5).
  + So với bản có room +R: thắng GANC+R 17/24 (+0.51 pp D_U, 55/78 lượt; held-out 14/20 +0.47) và 17/20 (+0.53 pp Test, 47/66 lượt; held-out 14/16 +0.59). So với max 12 baseline từng hàng: 13/24 (+0.09) D_U và 14/20 (+0.33) Test.
  - PHẢI NÓI THẲNG (PHIEU_DU_KIEN Mục 3.1, 3.2, 3.6):
  + GANC (không room) là baseline mạnh nhất Nhóm A ở 19/24 hàng D_U; 12/24 hàng chênh tuyệt đối < 1 pp; khi bỏ room thì MNG^- và GANC hòa nhau trên D_U thường (57.68 vs 57.58, p=0.46), và GANC+R nhỉnh nhẹ trên CUB (-0.12) & Herb (-0.42).
  + Theo ảnh (Micro All, Bảng S6): MNG-2p-s trung bình cao nhất (63.54) nhưng chỉ đứng đầu 9/24 hàng; GCA-Agg+R cao hơn 5.3 pp trên IN100 BaCon (gần ngang Macro 75.8 vs 76.8 và cao hơn Few/uFew) & 8.3 pp trên IN100 SelEx (nguyên nhân chưa được kiểm chứng).
  + Nếu đưa AvgLink (50/50) vào Nhóm A thì MNG-2p-s chỉ thắng 13/24 (+0.20) và 12/20 (+0.55); nhưng khi so cùng kiểu room (Bảng S8), MNG thắng AvgLink 22--23/24 (+3.34 đến +4.21 pp) và 18--19/20 (+2.94 đến +3.76 pp).
- **Visible marker** (`sections/04_experiments.tex:40`): `\noindent\textbf{[TODO --- Section 4.2 (Main Results, $\sim 0.65$ page): analyze Table~\ref{tab:main_du_test}, Tables S1--S6, S8, S14, with `

### 15. `sections/04_experiments.tex:47`
- TODO (Mục 4.3 --- Đóng góp 1: Bảng 2, gợi ý ~0.45 trang):
  - Dữ kiện Bảng \ref{tab:room_plugin} (PHIEU_DU_KIEN Mục 1.2 & 3.5):
  + Cắm chung trần R_a (từ Pass 1 của MNG^-) giúp cả 6/6 luật tăng All: +1.02 đến +2.03 pp D_U (21--24/24 hàng, 6/6 tập) và +1.22 đến +2.28 pp Test (18--20/20 hàng, 5/5 tập). Riêng CUB: mức tăng của AvgLink, Sparse-AvgLink, GCA-Agg chỉ ~0.06 pp.
  + Báo cả 2 cách chấm: trên D_U, New Hungarian hầu như không tăng (-0.46 đến +0.04 pp; riêng MNG 51.88 -> 51.74, tăng chủ yếu ở Old +2.74 pp), trong khi New_kp (Keep-Known) tăng mạnh ở cả 6 luật (+4.71 đến +7.23 pp D_U; +5.71 đến +8.50 pp Test).
  + Dẫn kiểm chứng tự ước lượng (Bảng S7): cả 5 luật tự tính room từ Pass 1 của chính nó đều tăng mạnh, không luật nào vượt MNG-2p-s, và SharedR còn nhỉnh nhẹ hơn SelfR (+0.03 đến +0.39 pp).
  + Dẫn kiểm toán tràn room (Bảng S11): gán lại cosin đổi 7.04% nhãn, tăng All +1.53 pp, giữ nhiễm Known 29.9% -> 30.2%, chỉ 3.3% neo vượt R_a.
- **Visible marker** (`sections/04_experiments.tex:53`): `\noindent\textbf{[TODO --- Section 4.3 (Plug-In Room Gate, $\sim 0.45$ page): analyze Table~\ref{tab:room_plugin}, Tables S7 \& S11.]}`

### 16. `sections/04_experiments.tex:58`
- TODO (Chú thích Hình 2, 3-4 dòng + gắn nhãn AI hỗ trợ vẽ hình theo C2):
  - (a) Quét lệch hình dạng IR=1..200 (trung bình 4 tổ hợp, D_L cân bằng / D_U lệch): từ IR>=10 trở lên MNG-2p-s và MNG^- gần trùng nhau (79.57/79.66, 75.70/75.58, 74.07/74.10, 72.45/72.66); phần hơn GANC+R (+4.0 pp, 16/16 ô) đến từ LUẬT GỘP, còn room chỉ mở ra để tránh sụp đổ của MNG-2p (-7.33 pp). Ở IR 100/200 thì AvgLink+R nhỉnh hơn (74.3/72.8 vs 74.1/72.5).
  - (b) Quét tỷ lệ nhãn thật r=0.33..17.5 (trục log, trung bình 4 cấu hình đủ 9 mốc): MNG-2p-s ổn định qua 17.5x trong khi MNG (50/50) gãy tại 2x và MNG-2p (clip 10) gãy tại 17.5x. Từng tổ hợp riêng và CUB (7.4x, 10.2x) ở Hình S1.
- **Visible marker** (`sections/04_experiments.tex:61`): `\caption{\textbf{[TODO: Figure 2 caption --- (a) IR sweep ($1$--$200$) and (b) split-ratio stress ($r=0.33$--$17.5$); include in-place AI-as`

### 17. `sections/04_experiments.tex:68`
- TODO (Mục 4.4 --- Hình 2 + Bảng 3, 4, 5, gợi ý ~0.85 trang, 4 đoạn ngắn):
  - Đoạn 1 (Hình \ref{fig:stress}; PHIEU_DU_KIEN Mục 1.7, 3.8, 3.11):
  + Hình 2(a): KHÔNG viết room giúp tăng điểm khi lệch mạnh! Từ IR>=10 trở lên MNG-2p-s gần trùng MNG^- (-0.05 pp); phần hơn GANC+R (16/16 ô, +4.00 pp) là của luật gộp, còn room chỉ tự mở để không phá hỏng như MNG-2p (0/16, -7.33 pp). Nói thẳng: ở IR 100/200 trung bình 4 tổ hợp, AvgLink+R nhỉnh hơn (74.3/72.8 vs 74.1/72.5), và trên IN100 đóng băng IR>=50 thua AvgLink+R 4.3--6.3 pp.
  + Hình 2(b): MNG-2p-s tránh sụp đổ tại 17.5x (+4.8 đến +16.9 pp so với MNG-2p). Một câu về CUB (Hình S1): tỷ lệ thật 7.4x và 10.2x (n_val=0 kích hoạt fallback về MNG^- đạt 65.1 vs 50/50 58.8), nhưng GANC+R nhỉnh hơn MNG-2p-s ở cả hai mức (65.0 vs 64.7; 66.0 vs 65.1).
  - Đoạn 2 (Bảng \ref{tab:dino_trans}: DINO ViT-B/16; PHIEU_DU_KIEN Mục 1.8 & 3.4):
  + Mặc định MNG-2p-s (không cờ balanced). Nói thẳng: trên 6 hàng Test_trans room gần như không tác động (-0.12 đến +0.42 pp vs MNG^-); MNG-2p-s đứng đầu 4/6 hàng, còn trên IN100 BaCon 100e thì GANC+R (80.4) & CW-2C (80.4) > 2p-s (80.3), trên 200e thì CW-2C (81.9, gốc 81.9467) > 2p-s (81.5).
  + So với số đã công bố: trên IN100 cả BaCon-S (83.7) và LTL (88.4) đều cao hơn số tốt nhất của ta (81.5); trên C100 ta (69.4) hơn BaCon-S (67.2) nhưng thua LTL (74.4).
  + Một câu Test quy nạp DINO (Bảng S9): vượt rõ ở IN100 BaCon 100e (77.2 vs 75.8), hòa trong SD ở IN100 RLCD (65.87 vs GANC+R 65.86) và C100 BaCon 100e (59.86 vs Sparse-AvgLink+R 59.76), thua nhẹ ở C100 RLCD (53.3 vs GDL+R 53.9) và IN100 BaCon 200e (75.7 vs Sparse-AvgLink+R 75.9).
  - Đoạn 3 (Bảng \ref{tab:herb200}: Herbarium 200ep & DINOv2 đóng băng Bảng S10; PHIEU_DU_KIEN Mục 1.8, 3.3, 3.9):
  + Herbarium 200ep Micro: Nói thẳng MNG-2p-s CHỈ hơn HEAD trên BaCon (59.2 vs 47.1; hơn GANC+R +4.5 pp; ngang CiPR 59.2, dưới RLCD công bố 60.2). Trên SimGCD thua HEAD 2.6 pp (55.3 vs 57.9), trên RLCD thua HEAD 6.5 pp (50.7 vs 57.2) và thua FINCH (56.1).
  + DINOv2 đóng băng (Bảng S10, 6 tập, 1 lượt/tập): MNG-2p-s trung bình cao nhất 52.08% (MNG^- hơn GANC +2.28 pp), nhưng trên IN100 đóng băng AvgLink+R (84.9) & GDL+R (83.7) > MNG-2p-s (82.7), và trên C100 đóng băng GDL+R (74.4) > 2p-s (73.3).
  - Đoạn 4 (Bảng \ref{tab:ablation}: Ablation thống nhất & Thời gian Bảng S12; PHIEU_DU_KIEN Mục 1.6, 1.8, 3.6):
  + Đóng góp từng thành phần dưới giao thức duy nhất MNG-2p-s (bỏ W_{aa}: -7.12 High-IR / -5.09 FG trên D_U; bỏ Anchors&Room: -6.61 / -4.49; bỏ VolRatio: -5.50 / -4.32; bỏ MultiProto: -3.35 / -2.73; bỏ Room: -2.13 / -0.60; bỏ Jaccard: -0.42 / -0.35). Dẫn độ nhạy & \hat{C}/C ở Bảng S15--S16 và Hình S3--S4.
  + Thời gian (Bảng S12): 0.95 s (CUB) đến 12.19 s (Herbarium 19, 367 MB RAM / 1.18 GB VRAM); chậm hơn SSKM/CW-5C/AvgLink+R nhưng ngang GANC+R và nhanh hơn GDL+R.
- **Visible marker** (`sections/04_experiments.tex:82`): `\noindent\textbf{[TODO --- Section 4.4 (Stress Tests, DINO, Herbarium 200ep, Ablation \& Runtime, $\sim 0.85$ page): analyze Fig.~\ref{fig:s`

### 18. `sections/05_discussion_conclusion.tex:4`
- TODO (Mục 5 --- Discussion, Limitations & Conclusion, gợi ý ~0.45--0.55 trang):
  - PHẢI NÓI THẲNG toàn bộ giới hạn chính (PHIEU_DU_KIEN Mục 3.1--3.12):
  1) Biết trước tổng số lớp C (chưa tích hợp bộ ước lượng C như SEE-K; độ nhạy \hat{C}/C ở Bảng S16 & Hình S4).
  2) Tính hậu nghiệm: 4 hằng số gốc chọn trên 7 lượt phát triển và e^{2s} chỉnh sau khi xem lỗi lệch phân bố; đổi lại mất -0.89 pp (D_U) và -0.63 pp (Test) so với MNG-2p trên phân bố chuẩn 50/50.
  3) Khoảng cách hẹp với GANC / GANC+R (hòa GANC khi không room trên D_U thường; +0.5 pp khi có room; thua nhẹ trên CUB/Herb và CUB thiếu nhãn 7.4x/10.2x), đánh đổi Macro vs Micro (Micro D_U chỉ thắng 9/24; thua GCA-Agg+R trên IN100; Herbarium 200e thua HEAD trên SimGCD -2.6 và RLCD -6.5), và DINO IN100 thua số công bố BaCon-S/LTL.
  4) Số epoch host không đồng đều, mất ổn định sớm ở rlcd_cars seed 0, tương quan p-value cùng tập dữ liệu, và hiệu ứng room gần 0 trên CUB cho một số luật.
  - Chốt ngắn 3-4 dòng: giá trị thực tiễn của cổng room thích nghi (cắm được vào 6 luật) và MNG-2p-s (0.95--12.19 s không cần train lại).
  - Nhắc quy định IJCAI (C2): nếu nhắc tới gói mã nguồn tái lập trong phụ lục thì ghi rõ có AI hỗ trợ lập trình.
- **Visible marker** (`sections/05_discussion_conclusion.tex:12`): `\noindent\textbf{[TODO --- Section 5 (Discussion, Limitations \& Conclusion, $\sim 0.5$ page): see bullet checklist in \texttt{sections/05\_`

### 19. `tables/tab1_main_du_test.tex:46`
- TODO (Chú thích Bảng 1, 4-5 dòng):
  - Nguồn: PHIEU_DU_KIEN Mục 0, 0.1, 1.3, 1.4. Tất cả baseline ở đây là bản KHÔNG room (Avg, GDL, GCA, GANC = không room); 3 baseline không room còn lại (CW-2C, FINCH, Sparse-AvgLink) nằm ở Bảng S1 và không đổi tổng thắng 18/24 (+1.11 pp).
  - Ghi rõ số epoch không đồng đều: BaCon/SimGCD/RLCD 100e (riêng Herb: BaCon/SimGCD/SelEx 50e, RLCD 200e; bản 200e của BaCon/SimGCD ở Bảng 5), SelEx 20e (IN100/C100) hoặc 50e (Cars/Air/CUB/Herb). BaCon Cars/Air/CUB 5 seed, còn lại 3 seed.
  - HEAD của SelEx là n/a (không có đầu tuyến tính); trung bình HEAD (^\dagger) tính trên 18 hàng D_U. Viết tắt Test Best-11: GA=GANC, C5=CW-5C, C2=CW-2C, Av=AvgLink, SA=Sparse-AvgLink, GD=GDL. Hai số hòa sau làm tròn đều in đậm.
- **Visible marker** (`tables/tab1_main_du_test.tex:50`): `\caption{\textbf{[TODO: Table 1 caption --- main $D_U$ (24) and inductive Test (20) results vs.\ 11 room-free baselines; $^\dagger$HEAD mean`

### 20. `tables/tab2_room_plugin.tex:31`
- TODO (Chú thích Bảng 2, 3-4 dòng): PHIEU_DU_KIEN Mục 1.2 & 3.5. Cùng 5C micro, neo khóa và 1 trần R_a từ Pass 1 của MNG^-. Thêm +R tăng All ở 6/6 luật, 6/6 tập D_U và 5/5 tập Test (riêng CUB tăng ~0.06 pp ở AvgLink/Sp-Avg/GCA). Nêu cả 2 cách chấm: D_U Hungarian New gần không đổi (-0.46 đến +0.04) trong khi New_kp tăng +4.7 đến +7.2 pp (+5.7 đến +8.5 Test). Bản tự ước lượng room ở Bảng S7.
- **Visible marker** (`tables/tab2_room_plugin.tex:32`): `\caption{\textbf{[TODO: Table 2 caption --- plug-in anchor room gate (+R) across 6 merge rules on $D_U$ (24) and inductive Test (20).]}}`

### 21. `tables/tab3_dino_trans.tex:22`
- TODO (Chú thích Bảng 3, 3-4 dòng): PHIEU_DU_KIEN Mục 1.8 & 3.4. GA+R = GANC+R (có room R_a); M^- = MNG^-; 2p-s = MNG-2p-s mặc định (không cờ balanced). *1 seed cấu hình tác giả.
  - Nói thẳng: trên 6 hàng này room tự nới nên 2p-s sát M^- (-0.12 đến +0.42 pp); trên IN100 BaCon 100e thì GANC+R (80.4) & CW-2C (80.4) > 2p-s (80.3); trên 200e thì CW-2C (81.9, số gốc 81.9467) > 2p-s (81.5).
  - Nói thẳng về số đã công bố: trên IN100 cả BaCon-S (83.7) và LTL (88.4) đều cao hơn số tốt nhất của ta (81.5); trên C100 ta (69.4) hơn BaCon-S (67.2) nhưng thua LTL (74.4). Đủ 15 phương pháp và Test quy nạp ở Bảng S9.
- **Visible marker** (`tables/tab3_dino_trans.tex:25`): `\caption{\textbf{[TODO: Table 3 caption --- DINO ViT-B/16 transductive Test (Class-average All \%, default MNG-2p-s; GA+R denotes GANC+R; *1`

### 22. `tables/tab4_ablation.tex:25`
- TODO (Chú thích Bảng 4, 2-4 dòng): PHIEU_DU_KIEN Mục 1.6 & 3.6. Ablation 1 giao thức MNG-2p-s (54 lượt). High-IR = IN100/C100/Herb (Test: IN100/C100), FG = Cars/Air/CUB. KHÔNG nhận W_{aa} là ý tưởng mới. Room 50/50 & MNG-2p cao hơn nhẹ trên phân bố chuẩn nhưng sập khi lệch tỷ lệ/IR (Hình 2).
- **Visible marker** (`tables/tab4_ablation.tex:26`): `\caption{\textbf{[TODO: Table 4 caption --- unified ablation under default MNG-2p-s (54 runs; High-IR vs.\ FG, $D_U$ and inductive Test).]}}`

### 23. `tables/tab5_herb_200ep.tex:18`
- TODO (Chú thích Bảng 5, 2-3 dòng): PHIEU_DU_KIEN Mục 1.8 & 3.3. Herbarium 19 (683 lớp, 200ep, 3 seed, trung bình theo ảnh Micro All %). GA+R = GANC+R.
  - PHẢI NÓI THẲNG: MNG-2p-s CHỈ hơn HEAD trên BaCon (59.2 vs 47.1; hơn GANC+R +4.5 pp; ngang CiPR 59.2, dưới RLCD công bố 60.2). Trên SimGCD thua HEAD 2.6 pp (55.3 vs 57.9), trên RLCD thua HEAD 6.5 pp (50.7 vs 57.2).
- **Visible marker** (`tables/tab5_herb_200ep.tex:20`): `\caption{\textbf{[TODO: Table 5 caption --- Herbarium 19 (200 epochs, 3 seeds, image-average Micro All \%); GA+R denotes GANC+R.]}}`

### 24. `tables/tabS10_runtime_memory.tex:55`
- TODO (Chú thích Bảng Thời gian & Bộ nhớ): PHIEU_DU_KIEN Mục 1.8. Thời gian fallback bằng 0.000 s ở mọi tập nên bỏ cột FB. MNG-2p-s mất 0.95 s (CUB) đến 12.19 s (Herbarium 19).
- **Visible marker** (`tables/tabS10_runtime_memory.tex:56`): `\caption{\textbf{[TODO: Stage-by-stage runtime (s) and peak RAM/VRAM (MB) breakdown (cosine fallback time is 0.000 s on all benchmarks).]}}`

### 25. `tables/tabS11_datasets_cfg.tex:18`
- TODO (Chú thích Bảng Dữ liệu & Cấu hình): PHIEU_DU_KIEN Mục 0.1. Max/Min/True IR đo trực tiếp trên D_L+D_U (IN100-LT đạt IR thật 213.3; C100-LT thường gọi IR 100 nhưng IR thật 112.5). *Trên Herbarium, bản 200ep của BaCon & SimGCD nằm ở Bảng 5. Bốn hàng dev = BaCon trên C100/Cars/Air/CUB.
- **Visible marker** (`tables/tabS11_datasets_cfg.tex:19`): `\caption{\textbf{[TODO: Dataset statistics (measured on $D_L \cup D_U$) and per-host training epochs, seed counts, and dev/held-out split.]}`

### 26. `tables/tabS12_seed_deltas.tex:46`
- TODO (Chú thích Bảng Dao động theo seed): PHIEU_DU_KIEN Mục 0.1, 1.3, 1.4. Hiệu số ghép cặp theo từng seed train (MNG-2p-s trừ đối chứng). Lưu ý rlcd_cars seed 0 có dao động loss sớm (ep 3, 7, 14) nên HEAD = 31.4 so với 57.9/58.7 ở s1/s2; vẫn giữ nguyên không loại bỏ (nếu bỏ thì Cars RLCD D_U vẫn thắng 59.69 vs 59.17, nhưng Test thành thua sát 57.75 vs CW-2C 57.81).
- **Visible marker** (`tables/tabS12_seed_deltas.tex:47`): `\caption{\textbf{[TODO: Seed-level paired differences ($\text{mean}\pm\text{sd}$, pp) of MNG-2p-s minus GANC, GANC+R, and $\mathrm{MNG}^-$ a`

### 27. `tables/tabS13a_sensitivity.tex:43`
- TODO (Chú thích Bảng S15): Đổi từng hằng số một lần trên BaCon IN100 (held-out), C100 (dev), CUB (dev) (3 seed). KHÔNG dùng mặc định ở đỉnh trên C100/CUB để chứng minh ổn định; nêu held-out IN100 (đổi tối đa 1.9 pp theo k, 1.4 theo MICRO, <0.6 các hằng số khác; k=2 hơn mặc định 0.3 pp) và dẫn Bảng S18 cho SimGCD/RLCD held-out.
- **Visible marker** (`tables/tabS13a_sensitivity.tex:44`): `\caption{\textbf{[TODO: One-at-a-time hyperparameter sensitivity of locked MNG-2p-s on BaCon (* locked default; C100/CUB are dev rows, IN100`

### 28. `tables/tabS13b_chat_sweep.tex:41`
- TODO (Chú thích Bảng S16): Ghi rõ 4 điểm từ PHIEU_DU_KIEN: (1) trên C100 tại 0.8C thì C_hat bị chặn ở 81 (K=80, còn đúng 1 cụm cho 20 lớp Novel); (2) trên IN100, MNG-2p-s vẫn cao nhất tại 0.8C (69.01 D_U, 70.27 Test); (3) trên Test trung bình MNG-2p-s ngang MNG^- (64.23 vs 64.18), câu tụt dưới bản không room chỉ đúng với trung bình D_U; (4) trên CUB tại 1.2C, MNG-2p-s (63.90) thấp hơn GANC (65.94).
- **Visible marker** (`tables/tabS13b_chat_sweep.tex:42`): `\caption{\textbf{[TODO: Per-dataset and mean robustness to mis-estimated class count $\hat{C}/C \in \{0.8, 0.9, 1.0, 1.1, 1.2\}$ (BaCon, 3 s`

### 29. `tables/tabS14_stress_s_offset.tex:24`
- TODO (Chú thích Bảng S17): Đối chứng lý do chọn e^{2s} và +5 trên đúng nơi chúng được đặt ra (quét IR 1..200 và quét tỷ lệ nhãn). Lưu ý s_coef=0 là 1.5x KHÔNG kẹp trần 10 (khác MNG-2p cũ): nó không sập ở 17.6x (74.20) nhưng sập nặng ở lệch hình dạng IR>=10 (68.16 vs 75.45); s_coef=1 vẫn sập rõ ở IR>=10 (71.96, -3.49 pp); s_coef=2 là điểm gãy giữ ổn định cả hai. Offset 0/5/10 gần như trùng nhau trên IR và chênh rất nhẹ trên tỷ lệ nhãn (+0.08 pp cho 5).
- **Visible marker** (`tables/tabS14_stress_s_offset.tex:25`): `\caption{\textbf{[TODO: Effect of the $s$ exponent ($e^{c s}$) and additive offset ($+b$) under balanced-$D_L$ / skewed-$D_U$ IR $1$--$200$ `

### 30. `tables/tabS15_sens_heldout.tex:43`
- TODO (Chú thích Bảng S18): Độ nhạy một chiều trên 2 host không dùng khi chọn hằng số (SimGCD và RLCD; lưu ý C100 và CUB dùng chung ảnh với hàng phát triển BaCon, 3 seed). Ghi thẳng mọi giá trị khác mặc định cho điểm cao hơn trên tập thường.
- **Visible marker** (`tables/tabS15_sens_heldout.tex:44`): `\caption{\textbf{[TODO: Hyperparameter sensitivity of locked MNG-2p-s on SimGCD and RLCD (hosts not used when selecting constants; C100 and `

### 31. `tables/tabS1a_noR_du.tex:44`
- TODO (Chú thích Table S1): đủ 11 baseline KHÔNG room (gồm CW-2C, FINCH, Sparse-AvgLink không hiển thị ở Bảng 1) + MNG^- + MNG-2p-s trên D_U (24 hàng). HEAD (^\dagger) trên 18 hàng khác SelEx.
- **Visible marker** (`tables/tabS1a_noR_du.tex:45`): `\caption{\textbf{[TODO: Table S1 caption --- all 11 room-free baselines versus $\mathrm{MNG}^-$ and MNG-2p-s on D U (24 settings).]}}`

### 32. `tables/tabS1b_plusR_du.tex:45`
- TODO (Chú thích Table S2): các baseline gắn thêm room R_a (+R) cùng MNG^-, MNG-2p (bản 1.5x cũ không s) và MNG-2p-s trên D_U (24 hàng). Rank tính trên 13 phương pháp (MNG-2p-s + 12 baseline, không gồm MNG^- và MNG-2p). BẮT BUỘC giải thích vì sao MNG-2p cao nhất ở đa số hàng chuẩn nhưng KHÔNG được chọn: nó sập nặng khi D_U lệch mạnh (0/16 ô IR>=10, -7.33 pp) và ở tỷ lệ 17.5x (Hình 2).
- **Visible marker** (`tables/tabS1b_plusR_du.tex:46`): `\caption{\textbf{[TODO: Table S2 caption --- baselines augmented with the shared room gate (+R), $\mathrm{MNG}^-$, MNG-2p (old fixed-1.5 var`

### 33. `tables/tabS2a_noR_test.tex:39`
- TODO (Chú thích Table S3): đủ 11 baseline KHÔNG room (gồm CW-2C, FINCH, Sparse-AvgLink không hiển thị ở Bảng 1) + MNG^- + MNG-2p-s trên Test_ind (20 hàng). HEAD (^\dagger) trên 15 hàng khác SelEx.
- **Visible marker** (`tables/tabS2a_noR_test.tex:40`): `\caption{\textbf{[TODO: Table S3 caption --- all 11 room-free baselines versus $\mathrm{MNG}^-$ and MNG-2p-s on Test ind (20 settings).]}}`

### 34. `tables/tabS2b_plusR_test.tex:40`
- TODO (Chú thích Table S4): các baseline gắn thêm room R_a (+R) cùng MNG^-, MNG-2p (bản 1.5x cũ không s) và MNG-2p-s trên Test_ind (20 hàng). Rank tính trên 13 phương pháp (MNG-2p-s + 12 baseline, không gồm MNG^- và MNG-2p). BẮT BUỘC giải thích vì sao MNG-2p cao nhất ở đa số hàng chuẩn nhưng KHÔNG được chọn: nó sập nặng khi D_U lệch mạnh (0/16 ô IR>=10, -7.33 pp) và ở tỷ lệ 17.5x (Hình 2).
- **Visible marker** (`tables/tabS2b_plusR_test.tex:41`): `\caption{\textbf{[TODO: Table S4 caption --- baselines augmented with the shared room gate (+R), $\mathrm{MNG}^-$, MNG-2p (old fixed-1.5 var`

### 35. `tables/tabS3_keep_known.tex:27`
- TODO (Chú thích Bảng S5): PHIEU_DU_KIEN Mục 1.5 (Keep-Known; HEAD ^\dagger trên 18/15 hàng khác SelEx).
- **Visible marker** (`tables/tabS3_keep_known.tex:28`): `\caption{\textbf{[TODO: Keep-Known evaluation ($\text{All}_{\text{kp}}, \text{Old}_{\text{kp}}, \text{New}_{\text{kp}}$) on $D_U$ and induct`

### 36. `tables/tabS4_micro_all_du.tex:43`
- TODO (Chú thích Bảng Micro All): PHIEU_DU_KIEN Mục 3.2 & 3.3. Nêu rõ 2p-s trung bình cao nhất (63.5) nhưng chỉ dẫn đầu 9/24; GCA+R cao hơn 5.3 pp (IN100 BaCon, gần ngang Macro 75.8 vs 76.8 và cao hơn Few/uFew) & 8.3 pp (IN100 SelEx); HEAD cao hơn ở Air SimGCD (-0.5) và Herb RLCD (-6.5).
- **Visible marker** (`tables/tabS4_micro_all_du.tex:44`): `\caption{\textbf{[TODO: Image-average (Micro) All accuracy (\%) on $D_U$ across 24 settings; $^\dagger$HEAD mean over 18 non-SelEx rows.]}}`

### 37. `tables/tabS5_self_room.tex:20`
- TODO (Chú thích Bảng Self-Room): PHIEU_DU_KIEN Mục 1.2 (Suite 9). Mỗi luật tự tính room từ Pass 1 của chính nó; không luật nào vượt MNG-2p-s; SharedR từ MNG^- thực tế nhỉnh hơn SelfR (+0.03 đến +0.39 pp).
- **Visible marker** (`tables/tabS5_self_room.tex:21`): `\caption{\textbf{[TODO: Self-estimated Pass-1 room (SelfR) versus shared $\mathrm{MNG}^-$ room (SharedR) across all six merge rules.]}}`

### 38. `tables/tabS6_matched_4room.tex:18`
- TODO (Chú thích Bảng Matched 4-room): PHIEU_DU_KIEN Mục 1.4 & 3.6. Cùng kiểu room, MNG thắng AvgLink 22-23/24 (+3.34 đến +4.21 pp) và 18-19/20 (+2.94 đến +3.76 pp).
- **Visible marker** (`tables/tabS6_matched_4room.tex:19`): `\caption{\textbf{[TODO: Matched 4-room comparison between MNG and AvgLink across all four hosts.]}}`

### 39. `tables/tabS7_dino_full.tex:32`
- TODO (Chú thích Bảng DINO đầy đủ): PHIEU_DU_KIEN Mục 1.8 & 3.4. Ghi rõ +R là có room R_a; trên Test_ind có 2 hàng hòa trong SD (IN100 RLCD 65.87 vs GA+R 65.86; C100 BaCon 100e 59.86 vs SA+R 59.76); trên IN100 BaCon 200e Test_trans thì CW-2C = 81.9 (81.9467) > 2p-s 81.5.
- **Visible marker** (`tables/tabS7_dino_full.tex:33`): `\caption{\textbf{[TODO: Full DINO ViT-B/16 comparison across transductive Test, inductive Test, and $D_U$.]}}`

### 40. `tables/tabS8_frozen_dinov2.tex:20`
- TODO (Chú thích Bảng Frozen DINOv2): PHIEU_DU_KIEN Mục 1.8 & 3.9. MNG-2p-s trung bình cao nhất (52.08%); không room MNG^- (50.80) > GANC (48.52) +2.28 pp; nói thẳng trên IN100 đóng băng Avg+R (84.91) & GDL+R (83.66) > 2p-s (82.65), trên C100 đóng băng GDL+R (74.42) > 2p-s (73.28).
- **Visible marker** (`tables/tabS8_frozen_dinov2.tex:21`): `\caption{\textbf{[TODO: Frozen DINOv2 embeddings across 6 benchmarks ($D_U$ Class-average All \%, 1 run per dataset).]}}`

### 41. `tables/tabS9_overflow_audit.tex:20`
- TODO (Chú thích Bảng Kiểm toán tràn room): PHIEU_DU_KIEN Mục 1.5.
- **Visible marker** (`tables/tabS9_overflow_audit.tex:21`): `\caption{\textbf{[TODO: Pre- vs.\ post-reassignment accuracy, Known contamination, and anchor room-overflow audit on MNG-2p-s ($D_U$, 24 set`

### 42. `supplementary.tex:33`
- TODO (Tiêu đề Phụ lục --- tác giả đồng bộ với tiêu đề chính sau khi tự đặt):
- **Visible marker** (`supplementary.tex:34`): `\title{Supplementary Material: [TODO: Author Title]}`

### 43. `supplementary.tex:52`
- TODO (Phụ lục A, 5-7 dòng):
  - Dẫn Bảng S1 (D_U 11 baseline KHÔNG room, gồm CW-2C, FINCH, Sparse-AvgLink vắng ở Bảng 1), Bảng S2 (D_U các bản +R + MNG-2p cũ + hạng trung bình & p_Holm), Bảng S3 (Test quy nạp 11 baseline không room), Bảng S4 (Test quy nạp các bản +R + MNG-2p cũ), Bảng S5 (Keep-Known đầy đủ), Bảng S6 (Micro All trên D_U).
  - Bắt buộc nhắc lý do KHÔNG chọn MNG-2p (cao nhất ở đa số hàng chuẩn nhưng sụp đổ ở lệch IR/tỷ lệ), cảnh báo tương quan p-value, và HEAD ^\dagger trên 18/15 hàng khác SelEx.
- **Visible marker** (`supplementary.tex:55`): `\noindent\textbf{[TODO --- Appendix A: introduce Tables~\ref{tab:supp_s1a_du_nor}, \ref{tab:supp_s1b_du_plusr}, \ref{tab:supp_s2a_test_nor},`

### 44. `supplementary.tex:65`
- TODO (Phụ lục B, 4-5 dòng): dẫn Bảng S7 (SelfR vs SharedR trên 6 luật) và Bảng S8 (so cùng 4 kiểu room MNG vs AvgLink trên đủ 4 host gồm RLCD).
- **Visible marker** (`supplementary.tex:66`): `\noindent\textbf{[TODO --- Appendix B: introduce Tables~\ref{tab:supp_self_room} and \ref{tab:supp_matched_4room}.]}`

### 45. `supplementary.tex:72`
- TODO (Phụ lục C, 4-5 dòng): dẫn Bảng S9 (DINO đủ Test_trans, Test_ind, D_U) và Bảng S10 (DINOv2 đóng băng 6 tập, cả không room và +R).
- **Visible marker** (`supplementary.tex:73`): `\noindent\textbf{[TODO --- Appendix C: introduce Tables~\ref{tab:supp_dino_full} and \ref{tab:supp_frozen}.]}`

### 46. `supplementary.tex:79`
- TODO (Phụ lục D, 5-6 dòng): dẫn Bảng S11 (kiểm toán tràn room & gán lại cosin), Bảng S12 (thời gian tách pha & RAM/VRAM, bỏ cột FB vì toàn 0), Bảng S13 (thống kê 6 tập dữ liệu đo từ D_L+D_U, số epoch & seed từng host), và Bảng S14 (hiệu số ghép cặp theo từng seed train + ghi chú rlcd_cars seed 0 mất ổn định sớm ở epoch 3, 7, 14).
- **Visible marker** (`supplementary.tex:80`): `\noindent\textbf{[TODO --- Appendix D: introduce Tables~\ref{tab:supp_overflow}, \ref{tab:supp_runtime}, \ref{tab:supp_datasets}, and \ref{t`

### 47. `supplementary.tex:89`
- TODO (Phụ lục E --- Công thức & tham số từng baseline, tác giả viết lời dẫn ngắn cho từng mục bên dưới):
  - Đặc biệt bắt buộc có công thức đầy đủ cho Cap-Ward (2C & 5C) vì không có nguồn trích xuất bản.
  - Tất cả các baseline dùng cùng đặc trưng chuẩn hóa L2 và cùng hạt giống gom cụm (0, 1, 2); các phương pháp 5C chia sẻ cùng tập micro-prototype 5C và khóa neo Known.
- **Visible marker** (`supplementary.tex:92`): `\noindent\textbf{[TODO --- Appendix E prose: briefly introduce the exact baseline formulations and fixed hyperparameters below.]}`

### 48. `supplementary.tex:120`
- TODO (Phụ lục F, 6-8 dòng): dẫn Hình S1 (từng tổ hợp quét IR & stress tỷ lệ + CUB 7.4x/10.2x), Hình S2 (cơ chế thể tích nội bộ W_{aa}), Bảng S15 & Hình S3 (độ nhạy BaCon: IN100 held-out, C100/CUB dev), Bảng S16 & Hình S4 (sai số số lớp \hat{C}/C từng tập & trung bình, nêu rõ C100 bị chặn ở 81 và CUB ở 1.2C), Bảng S17 (đối chứng e^{2s} và +5 trên quét IR 1..200 và tỷ lệ nhãn 0.33..17.6x + CUB), và Bảng S18 (độ nhạy trên 2 host hoàn toàn held-out SimGCD & RLCD). Gắn nhãn AI hỗ trợ vẽ hình.
- **Visible marker** (`supplementary.tex:121`): `\noindent\textbf{[TODO --- Appendix F: introduce Figs.~\ref{fig:supp_per_pool}--\ref{fig:supp_chat} and Tables~\ref{tab:supp_sens}--\ref{tab`
- **Visible marker** (`supplementary.tex:126`): `\caption{\textbf{[TODO: Figure S1 caption --- per-pool imbalance sweeps, per-setting split-ratio curves, and CUB BaCon low-label ratios (7.4`
- **Visible marker** (`supplementary.tex:133`): `\caption{\textbf{[TODO: Figure S2 caption --- candidate edge score ratios and $3\times 2$ volume-normalization diagnostic ($W_{aa}$).]}}`
- **Visible marker** (`supplementary.tex:145`): `\caption{\textbf{[TODO: Figure S3 caption --- one-at-a-time hyperparameter sensitivity of locked MNG-2p-s (BaCon, mean of IN100, C100, CUB, `
- **Visible marker** (`supplementary.tex:152`): `\caption{\textbf{[TODO: Figure S4 caption --- robustness to mis-estimated class count $\hat{C}/C \in [0.8, 1.2]$ across seven grouping metho`
