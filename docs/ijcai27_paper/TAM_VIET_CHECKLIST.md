# Danh sach cac cho % TAM VIET con trong trong bo LaTeX IJCAI-27


### 1. `main.tex:49`
- TAM VIẾT (Tóm tắt, tối đa 200 từ --- hạn nộp 18:59 ngày 05/01):
  - Nguồn duy nhất: PHIEU_DU_KIEN.md (Mục 1.1--1.9, Mục 2 Không được viết, Mục 3 Phải nói thẳng).
  - 3 trọng tâm theo thứ tự chốt:
  (1) Cổng room 2 lượt tự ước lượng và tự nới theo độ phân tán e^{2s} cho neo Known: cắm được vào 6/6 luật gộp, tăng All (+1.02 đến +2.03 pp D_U; +1.22 đến +2.28 pp Test quy nạp) trên 6/6 tập D_U và 5/5 tập Test, và tăng New_kp (+4.7 đến +8.5 pp).
  (2) MNG-2p-s: hạng trung bình tốt nhất (1.71/13 D_U; 1.45/13 Test), thắng tốt nhất trong 11 baseline gốc không room ở 18/24 D_U (+1.11 pp) và 16/20 Test (+1.41 pp), hơn HEAD của host 18/18 D_U (+11.4 pp) và 15/15 Test (+9.0 pp). Luật MNG hơn GANC khi D_U lệch mạnh (16/16 ô IR>=10, +4.0 pp) và trên DINOv2 đóng băng (+2.3 pp không room), nhưng hòa GANC trên D_U thường khi không có room.
  (3) Bộ đánh giá: 12 baseline, 4 host (BaCon, SimGCD, SelEx, RLCD), 2 backbone (DINOv2, DINO), 6 tập dữ liệu, cả 2 cách chấm Hungarian và Keep-Known, chạy trong 0.95--12.19 giây không cần train lại.
  - TUYỆT ĐỐI KHÔNG đưa các câu bị bác ở Mục 2 (không 19/24 best-of-all, không W_aa +9.4, không 12x nhanh hơn, không cú sốc epoch 1, không gọi 4 host là 4 backbone, không gọi D_U là transductive splits).
- **Visible marker** (`main.tex:56`): `\textbf{[TAM VIET: Abstract ($\le 200$ words; xem ghi chu trong \texttt{main.tex} va \texttt{PHIEU\_DU\_KIEN.md}).]}`

### 2. `main.tex:67`
- TAM VIẾT (Tuyên bố đạo đức, 4-6 dòng):
  - Dữ liệu đều là bộ benchmark ảnh công khai (IN100, C100, Herb19, Cars, Aircraft, CUB), không dữ liệu cá nhân.
  - Lưu ý trung thực: cải thiện trung bình theo lớp nhưng hiệu quả trên lớp hiếm Novel (uFew) và Micro All ở một số chế độ (như Herbarium RLCD 200e) còn hạn chế, cần kiểm toán trước khi triển khai thực tế.
- **Visible marker** (`main.tex:70`): `\textbf{[TAM VIET: Ethical Statement (4--6 dong).]}`

### 3. `main.tex:73`
- TAM VIẾT (Tuyên bố sử dụng AI theo quy định IJCAI 2027, 5-8 dòng):
  - Đối chiếu chi tiết trong file AI_USAGE.md để viết đúng sự thật những việc AI hỗ trợ (viết script đánh giá/vẽ hình/sinh bảng, kiểm tra số liệu, chỉnh sửa câu chữ sau khi tác giả tự viết) và khẳng định tác giả tự viết toàn bộ phần văn bản và chịu trách nhiệm khoa học.
- **Visible marker** (`main.tex:75`): `\textbf{[TAM VIET: Use of AI (doi chieu \texttt{AI\_USAGE.md}).]}`

### 4. `sections/01_introduction.tex:4`
- TAM VIẾT (Mục 1 --- Introduction, gợi ý ~0.8--0.9 trang, khoảng 3-4 đoạn + danh sách 3 đóng góp):
  - Đoạn 1 (Bài toán & nút cổ chai hậu xử lý): Giới thiệu GCD dài đuôi (trích \cite{vaze2022gcd,wen2023simgcd,bacon2023dagcd,liu2025rlcd}). Nêu hiện tượng uniform effect của k-means/SSKM \cite{xiong2009kmeans} và sự sụp đổ của đầu phân loại tuyến tính (HEAD): gom lại đặc trưng sẵn có bằng MNG-2p-s hơn chính HEAD của host 18/18 hàng D_U (+11.4 pp) và 15/15 hàng Test quy nạp (+9.0 pp) (PHIEU_DU_KIEN Mục 1.4).
  - Đoạn 2 (Vấn đề thực tế của neo Known & giới hạn các phương pháp gộp): Giữ neo Known giúp tránh gộp hai lớp đã biết, nhưng neo Known lại có xu hướng nuốt cụm Novel lân cận; đặt trần cố định theo tỷ lệ 50/50 thì sụp đổ khi D_U và D_L lệch tỷ lệ hoặc lệch hình dạng phân bố (Hình \ref{fig:stress}).
  - Đoạn 3 (Tóm tắt hướng tiếp cận & 3 đóng góp theo đúng thứ tự đã chốt):
  1) Cổng room hai lượt thích nghi độ phân tán e^{2s} cho neo Known: tự ước lượng từ Pass 1 không dùng nhãn D_U/Test lúc suy luận, tự nới khi các lớp lệch nhau, cắm được vào cả 6 luật gộp khác nhau và cải thiện đồng loạt (Bảng \ref{tab:room_plugin}, 6/6 tập D_U và 5/5 tập Test, tăng mạnh New_kp +4.7 đến +8.5 pp).
  2) MNG-2p-s (gộp láng giềng hai chiều chuẩn hóa theo thể tích có W_{aa} kết hợp cổng room trên): đạt hạng trung bình tốt nhất (1.71/13 D_U; 1.45/13 Test), thắng tốt nhất trong 11 baseline không room 18/24 D_U (+1.11 pp) và 16/20 Test (+1.41 pp). Nói thẳng: luật MNG hơn GANC khi D_U lệch mạnh (16/16 ô IR>=10, +4.0 pp) và trên đặc trưng DINOv2 đóng băng (+2.3 pp không room), còn trên D_U thường khi không room thì ngang GANC (57.68 vs 57.58).
  3) Bộ đánh giá so sánh rộng & trung thực: 12 baseline, 4 host (BaCon, SimGCD, SelEx, RLCD), 2 backbone (DINOv2, DINO), 6 benchmark, hai cách chấm Hungarian và Keep-Known, báo cáo rõ cả các trường hợp yếu/đánh đổi.
  - Chú ý Mục 2 PHIEU_DU_KIEN: KHÔNG dùng từ assumption-free/completely/load-bearing; KHÔNG đưa cú sốc epoch 1 vào Introduction.
- **Visible marker** (`sections/01_introduction.tex:12`): `\noindent\textbf{[TAM VIET --- Section 1 (Introduction, $\sim 0.8$ trang): xem gach dau dong va so trong \texttt{sections/01\_introduction.t`

### 5. `sections/02_related_work.tex:4`
- TAM VIẾT (Mục 2 --- Related Work, gợi ý ~0.45--0.55 trang, 3 đoạn ngắn):
  - Đoạn 1 (Generalized Category Discovery & Long-Tail GCD):
  + Nền tảng GCD: Vaze et al. \cite{vaze2022gcd}, SimGCD \cite{wen2023simgcd}, PromptCAL \cite{zhang2023promptcal}, InfoSieve \cite{rastegar2023infosieve}, SelEx \cite{rastegar2024selex}, CiPR \cite{hao2024cipr}, SPTNet \cite{wang2024sptnet}, CMS \cite{choi2024cms}.
  + Long-Tail GCD (chủ yếu can thiệp pha huấn luyện): BaCon \cite{bacon2023dagcd}, Li et al. \cite{li2024ltgcd}, LTL \cite{hoang2025ltl}, Zhao & Han \cite{zhao2025ltgcd}, RLCD \cite{liu2025rlcd}. Khác biệt: các phương pháp trên huấn luyện biểu diễn/đầu phân loại, còn MNG là lớp gom cụm hậu xử lý cắm trực tiếp lên đặc trưng của mọi host (hoặc DINO/DINOv2 đóng băng \cite{caron2021dino,oquab2024dinov2}).
  + Ước lượng số lớp chưa biết (unknown C): SEE-K \cite{yan2026seek} và các phương pháp ước lượng bậc mô hình; nêu rõ MNG giả sử biết trước C (giới hạn).
  - Đoạn 2 (Gom cụm đồ thị & phân cấp gần nhất --- BẮT BUỘC đối chiếu đúng bài gốc):
  + Normalized Cut \cite{shi2000ncut} & GANC \cite{tabatabaei2011ganc}: lưu ý thể tích đã bao gồm liên kết nội bộ W_{aa} (KHÔNG nhận W_{aa} là ý tưởng mới của bài này!). GANC tối đa hóa Delta-NAssoc, còn MNG dùng tỷ số W_{ab}/min(vol(a), vol(b)).
  + Graph Degree Linkage (GDL) \cite{zhang2012gdl}: đồ thị k-NN có hướng, triệt liên kết một chiều bằng tích W_{ab}W_{ba}/(|a||b|) mà không dùng W_{aa}.
  + FINCH \cite{sarfraz2019finch}: phân cấp láng giềng 1-NN không tham số; Ward \cite{ward1963hierarchical} & Cap-Ward (giảm phạt cỡ cụm chứ không chặn trần cứng N/C).
  + GCA \cite{otholt2024gca}: sửa lỗi bản cũ! GCA gốc CÓ HUẤN LUYỆN (phân cụm mịn kiểu SCAN rồi học đầu gộp cụm trên ViT), dùng tổng số cạnh thô cộng ràng buộc nhãn Known, và chỉ đánh giá trên benchmark cân bằng. Trong bài ta đánh giá phép gộp đồ thị kiểu GCA (GCA-Agg) trên cùng đặc trưng và cùng 5C micro-prototype.
  - Đoạn 3 (Tách biệt vị trí của bài): MNG tách rõ hai thành phần (khung gộp 5C + đồ thị thưa và cổng room hai lượt thích nghi độ phân tán) và kiểm chứng độc lập tác động của cổng room trên cả 6 luật gộp.
- **Visible marker** (`sections/02_related_work.tex:15`): `\noindent\textbf{[TAM VIET --- Section 2 (Related Work, $\sim 0.5$ trang): xem gach dau dong va cac khoa trich dan trong \texttt{sections/02`

### 6. `sections/03_method.tex:4`
- TAM VIẾT (Mục 3 --- Method, gợi ý ~1.3--1.5 trang gồm các công thức + Hình 1 + Thuật toán 1 đã dựng sẵn):
  - Giải thích ký hiệu đầu vào: D_L = {(x_i, y_i)}_{i=1}^{N_L} (K lớp Known), X_U = {x_j}_{j=1}^N (C tổng số lớp), vector chuẩn hóa L2. Khẳng định lúc chạy suy luận không đọc nhãn D_U/Test (và lưu ý ở mục thực nghiệm về việc chọn 4 hằng số trên tập phát triển và chỉnh công thức room hậu nghiệm --- PHIEU_DU_KIEN Mục 1.1).
  - Bố cục công thức & thuật toán dưới đây đã khóa khớp 100% với mng_v3_core.py (không thu nhỏ công thức bằng \small).
- **Visible marker** (`sections/03_method.tex:7`): `\noindent\textbf{[TAM VIET --- Mo dau Muc 3 (Problem Setup, 4--6 dong): gioi thieu ky hieu $D_L, X_U, K, C$, dan Hinh~\ref{fig:arch} va Thua`

### 7. `sections/03_method.tex:12`
- TAM VIẾT (Chú thích Hình 1, 3-4 dòng): mô tả 4 bước (5C micro + K neo -> đồ thị mutual k-NN Jaccard W giữ W_{aa} -> Pass 1 MNG^- ước lượng r_hat và s -> Pass 2 MNG-2p-s với trần R_a và quy tắc quay về MNG^- khi |A_val|<5 -> cắt cây & gán cosin), nhấn mạnh cổng room cắm được cho 6 luật (Bảng 2).
- **Visible marker** (`sections/03_method.tex:13`): `\caption{\textbf{[TAM VIET: Figure 1 caption --- overview of MNG-2p-s and the plug-in dispersion-adaptive anchor room gate.]}}`

### 8. `sections/03_method.tex:20`
- TAM VIẾT (Mục 3.1, ~10-12 dòng giải thích các công thức (1)-(5) bên dưới):
  - Khởi tạo M = K + M_U nút trên X_A = [X_L; X_U], với M_U = min(N, 5C) micro-prototype từ greedy cosine k-means và K neo Known từ D_L.
  - Đồ thị k-NN hai chiều M_mut = A \odot A^\top trọng số Jaccard (3), ma trận kề nút W = Q^\top w Q.
  - Thể tích vol(a) (4) bao gồm cả liên kết nội bộ W_{aa}, cập nhật cộng dồn vol(a) <- vol(a) + vol(b). NHẮC: KHÔNG nhận W_{aa} là ý tưởng mới (chuẩn hóa cắt Shi & Malik / GANC vốn dùng); chỉ giải thích vai trò tránh trường hợp cạnh đi ra duy nhất có tỷ số bằng 1 và dẫn Bảng \ref{tab:ablation}.
  - Điểm gộp MNG s(a,b) (5) so với các luật khác trên cùng đồ thị (GANC, GDL, Sparse-AvgLink, GCA-Agg).
- **Visible marker** (`sections/03_method.tex:25`): `\noindent\textbf{[TAM VIET --- Giai thich Muc 3.1 quanh cac phuong trinh (1)--(5).]}`

### 9. `sections/03_method.tex:48`
- TAM VIẾT (Mục 3.2, ~14-18 dòng giải thích rõ ràng các chi tiết phản biện 2 hỏi):
  - Hai ràng buộc khi gộp heap: (1) Anchor Lock cấm gộp a<K với b<K; (2) Anchor Room chặn gộp neo a<K với nút tự do b>=K nếu size(a) + size(b) - n_{L,a} > R_a.
  - Trình bày rõ cách ước lượng 2 lượt (6)-(8):
  + Pass 1 chạy chính thuật toán với R_a = +\infty (cùng cơ chế dự phòng cosin, cắt cây và gán tâm gần nhất như Pass 2) để thu nhãn sơ bộ \hat{y}^{(1)}.
  + Tập neo hợp lệ A_val = {a < K : n_{L,a} >= 3}. Nếu |A_val| < 5, trả về luôn phân vùng Pass 1 (MNG^-).
  + Ngược lại tính r_a (làm trơn tử số bằng max(..., 0.5)), trung vị \hat{r} = max(0.1, med r_a) KHÔNG kẹp trần trên 10, độ phân tán s = 1.4826 * MAD(log r_a), và trần R_a = \hat{r} n_{L,a} max(1.5, e^{2s}) + 5.
  + Giải thích trực giác: khi D_L và D_U đồng dạng (s nhỏ), hệ số gần 1.5 bảo vệ cụm Novel khỏi bị neo Known nuốt; khi hai tập lệch phân bố (s lớn), e^{2s} tự nới trần để không bị trần sai cắt hỏng lớp đầu.
  - Nêu rõ 3 chi tiết kỹ thuật Phản biện 2 yêu cầu:
  (i) Cơ chế dự phòng cosin (fallback) khi heap cạn mà số nhóm tự do >= m_min vẫn > C-K: KHÔNG kiểm tra room R_a, chỉ giữ Anchor Lock.
  (ii) Quy tắc cắt cây: cắt tại bước cuối còn >= C-K nhóm tự do hợp lệ (>= m_min); nếu không bước nào đạt C-K thì cắt tại bước cuối có số nhóm tự do hợp lệ lớn nhất.
  (iii) Bước gán lại tâm cosin cuối cùng KHÔNG áp trần R_a; kiểm toán tràn room ở Bảng S9 cho thấy chỉ 3.3% neo vượt R_a sau gán lại và độ chính xác tăng +1.53 pp.
  - Nêu rõ cổng room này là mô-đun độc lập, cắm trực tiếp được vào 6 luật gộp khác nhau (Bảng \ref{tab:room_plugin} & Bảng S5).
- **Visible marker** (`sections/03_method.tex:60`): `\noindent\textbf{[TAM VIET --- Giai thich Muc 3.2 quanh cac phuong trinh (6)--(8), co che fallback/cat cay/gan lai, va tinh cam them cua con`

### 10. `sections/04_experiments.tex:7`
- TAM VIẾT (Mục 4.1 --- Setup, gợi ý ~0.45 trang):
  - 6 benchmark: IN100-LT (IR 100, C=100), C100-LT (IR 100, C=100), Herbarium 19 (C=683, tự nhiên dài đuôi, không có Test riêng), Cars / Aircraft / CUB (IR 10, tinh tế).
  - 4 host (BaCon, SimGCD, SelEx, RLCD) trên 2 backbone (DINOv2 chính; DINO ViT-B/16 ở Bảng \ref{tab:dino_trans}); ghi rõ BaCon trên Cars/Air/CUB dùng 5 seed train, 21 hàng còn lại dùng 3 seed train (tổng 78 lượt train cho 24 hàng D_U & 20 hàng Test quy nạp; mỗi lượt trung bình 3 seed gom cụm).
  - Ghi rõ giao thức đánh giá:
  + Strictly inductive Test: mọi phương pháp đều khớp 100% trên D_U rồi gán cosin gần nhất sang Test.
  + Hai cách chấm: Hungarian (All, Old, New) và Keep-Known (All_kp, Old_kp, New_kp, cố định ID 0..K-1; n/a cho k-means, CW-2C, CW-5C, FINCH). Báo cả Macro (theo lớp) và Micro (theo ảnh, Bảng \ref{tab:herb200} & S4).
  + SelEx HEAD là n/a vì không có đầu phân loại tuyến tính (file đặc trưng lưu logits toàn 0); trung bình HEAD tính trên 18 hàng D_U / 15 hàng Test.
  - 12 baseline (chia rõ Nhóm A không room ở Bảng \ref{tab:main_du_test} vs nhóm cắm room ở Bảng \ref{tab:room_plugin} & S1/S2). Ghi chú ngắn gọn cách định nghĩa Cap-Ward, AvgLink-5C, Sparse-AvgLink-5C, GDL-5C, GCA-Agg-5C, GANC-5C.
  - Trung thực về chọn siêu tham số (PHIEU_DU_KIEN Mục 1.1 & 3.6): 4 hằng số gốc chọn trên 7 lượt phát triển (4 hàng DEV_SET), công thức room e^{2s} chỉnh sau khi xem lỗi E3 & 18x; lưu ý p-value Wilcoxon trên 24/20 hàng không độc lập tuyệt đối nên luôn đọc kèm kết quả theo từng tập (6/6 D_U, 5/5 Test).
- **Visible marker** (`sections/04_experiments.tex:16`): `\noindent\textbf{[TAM VIET --- Section 4.1 (Setup \& Protocol, $\sim 0.45$ trang): xem gach dau dong trong \texttt{sections/04\_experiments.`

### 11. `sections/04_experiments.tex:23`
- TAM VIẾT (Mục 4.2 --- Kết quả chính Bảng 1 & Bảng 2, gợi ý ~0.65 trang):
  - Dữ kiện Bảng \ref{tab:main_du_test} (PHIEU_DU_KIEN Mục 1.3 & 1.4):
  + So với 11 baseline không room (Nhóm A): MNG-2p-s thắng 18/24 D_U (+1.11 pp, held-out 14/20) và 16/20 Test quy nạp (+1.41 pp, held-out 13/16). So với đầu phân loại HEAD của host: thắng 18/18 D_U (+11.36 pp) và 15/15 Test (+8.99 pp); theo ảnh thắng 16/18 D_U (+6.87 pp; thua Air SimGCD -0.5 và Herb RLCD -6.5) và 15/15 Test (+8.97 pp).
  + Hạng trung bình trên 13 phương pháp (Bảng S1/S2): MNG-2p-s đứng #1 (1.71 D_U; 1.45 Test; 1.40 Micro Test; 1.29/9 & 1.20/9 Keep-Known).
  + So với đủ 12 baseline (kể cả đã gắn room R_a): thắng từng baseline với p_Holm <= 0.0164 D_U và <= 0.00059 Test; vs GANC-5C: 17/24 (+0.51 pp D_U, held-out 14/20 +0.47) và 17/20 (+0.53 pp Test, held-out 14/16 +0.59). So với max 12 baseline từng hàng: 13/24 (+0.09) D_U và 14/20 (+0.33) Test.
  - PHẢI NÓI THẲNG ngay tại đây (PHIEU_DU_KIEN Mục 3.1, 3.2, 3.5):
  + GANC-noR là đối thủ mạnh nhất của Nhóm A ở 19/24 hàng D_U; 12/24 hàng chênh tuyệt đối < 1 pp; khi bỏ room thì MNG^- và GANC-noR gần hòa trên D_U thường (57.68 vs 57.58, p=0.46), và GANC-5C nhỉnh nhẹ trên CUB (-0.12) & Herb (-0.42).
  + Theo ảnh (Micro All, Bảng S4): MNG-2p-s trung bình cao nhất (63.54) nhưng chỉ đứng đầu 9/24 hàng; GCA-Agg+R hơn 5.3 pp trên IN100 BaCon (gần ngang Macro 75.8 vs 76.8 và cao hơn Few/uFew) và 8.3 pp trên IN100 SelEx.
  + Nếu đưa AvgLink-5C-50 (dùng tiên nghiệm 50/50) vào Nhóm A thì MNG-2p-s chỉ thắng 13/24 (+0.20) và 12/20 (+0.55); nhưng khi so cùng kiểu room (Bảng S6), MNG thắng AvgLink-5C 22--23/24 (+3.34 đến +4.21 pp) và 18--19/20 (+2.94 đến +3.76 pp).
- **Visible marker** (`sections/04_experiments.tex:32`): `\noindent\textbf{[TAM VIET --- Section 4.2 (Main Results, $\sim 0.65$ trang): phan tich Bang~\ref{tab:main_du_test}, dan Bang S1--S4 \& S6, `

### 12. `sections/04_experiments.tex:39`
- TAM VIẾT (Mục 4.3 --- Đóng góp 1: Bảng 2, gợi ý ~0.45 trang):
  - Dữ kiện Bảng \ref{tab:room_plugin} (PHIEU_DU_KIEN Mục 1.2 & 3.4):
  + Cắm cùng trần R_a (từ Pass 1 của MNG^-) giúp cả 6/6 luật gộp tăng All: +1.02 đến +2.03 pp D_U (21--24/24 hàng, 6/6 tập) và +1.22 đến +2.28 pp Test quy nạp (18--20/20 hàng, 5/5 tập). Lưu ý trên CUB mức tăng của AvgLink, Sp-Avg và GCA-Agg chỉ ~0.06 pp.
  + Báo cả 2 cách chấm (PHIEU_DU_KIEN Mục 3.4): trên D_U, New Hungarian hầu như không tăng (-0.46 đến +0.04 pp; riêng MNG 51.88 -> 51.74, tăng chủ yếu ở Old +2.74 pp), trong khi New_kp (Keep-Known) tăng mạnh ở cả 6 luật (+4.71 đến +7.23 pp D_U; +5.71 đến +8.50 pp Test).
  + Dẫn kiểm chứng tự ước lượng (Bảng S5): cả 5 luật tự tính room từ Pass 1 của chính nó đều tăng mạnh, không luật nào vượt MNG-2p-s, và SharedR còn nhỉnh nhẹ hơn SelfR (+0.03 đến +0.39 pp).
  + Dẫn kiểm toán tràn room (Bảng S9): gán lại cosin đổi 7.04% nhãn, tăng All +1.53 pp, giữ nhiễm Known 29.9% -> 30.2%, chỉ 3.3% neo vượt R_a.
- **Visible marker** (`sections/04_experiments.tex:45`): `\noindent\textbf{[TAM VIET --- Section 4.3 (Plug-In Room Gate, $\sim 0.45$ trang): phan tich Bang~\ref{tab:room_plugin}, dan Bang S5 \& S9.]`

### 13. `sections/04_experiments.tex:50`
- TAM VIẾT (Chú thích Hình 2, 3-4 dòng): (a) quét lệch hình dạng IR=1..200 (trung bình 4 tổ hợp, D_L cân bằng / D_U lệch): MNG-2p-s tránh sụp đổ của bản 1.5x (-7.33 pp) và thắng GANC 16/16 ô IR>=10 (+4.0 pp), nhưng ở IR 100/200 thì AvgLink-5C-s nhỉnh hơn (74.3/72.8 vs 74.1/72.5). (b) quét tỷ lệ nhãn thật r=0.33..17.6 (trục log, trung bình 4 cấu hình đủ 9 mốc): MNG-2p-s ổn định qua 17.6x trong khi 50/50 gãy tại 2x và bản 1.5x bị clip 10 gãy tại 17.6x. Từng tổ hợp riêng và CUB (7.4x, 10.2x) ở Hình S1.
- **Visible marker** (`sections/04_experiments.tex:51`): `\caption{\textbf{[TAM VIET: Figure 2 caption --- (a) controlled imbalance sweep ($\mathrm{IR}=1$--$200$, mean of 4 pools) and (b) split-rati`

### 14. `sections/04_experiments.tex:58`
- TAM VIẾT (Mục 4.4 --- Hình 2 + Bảng 3, 4, 5, gợi ý ~0.85 trang, 4 đoạn ngắn):
  - Đoạn 1 (Hình \ref{fig:stress}: lệch phân bố IR & tỷ lệ nhãn; PHIEU_DU_KIEN Mục 1.8, 3.7, 3.11, 3.12):
  + Hình 2(a) IR>=10: MNG-2p-s cứu sụp đổ của bản 1.5x (0/16 -7.33 -> 9/16 -0.05 so với max 7 baseline), thắng GANC-5C 16/16 ô (+4.00 pp), hơn AvgLink-5C-s ở IR 1/10/50 nhưng thua nhẹ ở IR 100/200 (74.1/72.5 vs 74.3/72.8; riêng IN100 frozen IR>=50 thua AvgLink-5C-s 4.3--6.3 pp). Nói thẳng: ở chế độ này room tự mở ra nên MNG-2p-s gần bằng MNG^- (-0.05 pp).
  + Hình 2(b) tỷ lệ 0.33..17.6x: MNG-2p-s tránh gãy tại 17.3--17.8x (+4.8 đến +16.9 pp so với bản clip 10). Thêm 1 câu về CUB (Hình S1): tỷ lệ thật 7.4x và 10.2x (n_val=0 kích hoạt fallback về MNG^- đạt 65.1 vs 50/50 58.8), nhưng GANC-5C nhỉnh hơn MNG-2p-s ở cả hai mức (65.0 vs 64.7; 66.0 vs 65.1).
  - Đoạn 2 (Bảng \ref{tab:dino_trans}: DINO ViT-B/16; PHIEU_DU_KIEN Mục 1.9, 3.7, 3.9):
  + Dùng MNG-2p-s mặc định (không cờ balanced). Trên Test_trans, MNG-2p-s đứng đầu 4/6 hàng; nói thẳng ở IN100 BaCon 100e thì GANC (80.4) & CW2 (80.4) nhỉnh hơn (80.3), ở 200e thì CW2 (82.0) > 2p-s (81.5), và room gần như không tác động (-0.12 đến +0.42 pp vs MNG^-).
  + Một câu tóm tắt Test quy nạp DINO (Bảng S7): vượt rõ ở IN100 BaCon 100e (77.2 vs 75.8), hòa trong phạm vi SD ở IN100 RLCD (65.87 vs GANC 65.86) và C100 BaCon 100e (59.86 vs SpAvg 59.76), thua nhẹ ở C100 RLCD (53.3 vs GDL 53.9) và IN100 BaCon 200e (75.7 vs SpAvg 75.9).
  - Đoạn 3 (Bảng \ref{tab:herb200}: Herbarium 200ep & DINOv2 đóng băng Bảng S8; PHIEU_DU_KIEN Mục 1.9, 3.3, 3.8):
  + Herbarium 200ep Micro: BaCon + MNG-2p-s đạt 59.2% (hơn GANC +4.5 pp, ngang CiPR 59.2, vượt SimGCD 58.7, dưới RLCD công bố 60.2). Nói thẳng trên RLCD 200e tái lập: MNG-2p-s chỉ 50.7% Micro, thua HEAD (57.2) và FINCH (56.1).
  + DINOv2 đóng băng (Bảng S8, 6 tập, 1 lượt/tập): MNG-2p-s trung bình cao nhất 52.08% (MNG^- hơn GANC-noR +2.28 pp), nhưng trên IN100 đóng băng AvgLink-5C-s (84.9) & GDL (83.7) cao hơn MNG (82.7), và trên C100 đóng băng GDL (74.4) > MNG (73.3).
  - Đoạn 4 (Bảng \ref{tab:ablation}: Ablation thống nhất & Thời gian Bảng S10; PHIEU_DU_KIEN Mục 1.7, 1.9, 3.5):
  + Nêu rõ đóng góp từng thành phần dưới 1 giao thức duy nhất MNG-2p-s (bỏ W_{aa}: -7.12 High-IR / -5.09 FG trên D_U; bỏ Anchors&Room: -6.61 / -4.49; bỏ VolRatio: -5.50 / -4.32; bỏ MultiProto: -3.35 / -2.73; bỏ Room: -2.13 / -0.60; bỏ Jaccard: -0.42 / -0.35). Nói thẳng room 50/50 và 2p không s cao hơn +0.5..+1.2 pp trên phân bố chuẩn nhưng gãy khi lệch phân bố (Hình \ref{fig:stress}).
  + Thời gian chạy (Bảng S10): 0.95 s (CUB) đến 12.19 s (Herbarium 19, 367 MB RAM / 1.18 GB VRAM), chậm hơn SSKM/CW-5C/AvgLink nhưng ngang GANC và nhanh hơn GDL.
- **Visible marker** (`sections/04_experiments.tex:71`): `\noindent\textbf{[TAM VIET --- Section 4.4 (Stress Tests, DINO, Herbarium 200ep, Ablation \& Runtime, $\sim 0.85$ trang): phan tich Hinh~\re`

### 15. `sections/05_discussion_conclusion.tex:4`
- TAM VIẾT (Mục 5 --- Discussion, Limitations & Conclusion, gợi ý ~0.45--0.55 trang):
  - PHẢI NÓI THẲNG toàn bộ giới hạn chính (PHIEU_DU_KIEN Mục 3.1--3.12):
  1) Biết trước tổng số lớp C (chưa tích hợp bộ ước lượng C như SEE-K; độ nhạy \hat{C}/C ở Hình S4).
  2) Tính hậu nghiệm: 4 hằng số gốc chọn trên 7 lượt phát triển và hệ số phân tán e^{2s} sửa sau khi thấy lỗi E3/18x; đổi lại mất -0.89 pp (D_U) và -0.63 pp (Test) so với bản 1.5x trên phân bố chuẩn 50/50.
  3) Khoảng cách hẹp với GANC trong cùng khung (hòa khi không room trên D_U thường; +0.5 pp khi có room; thua nhẹ trên CUB/Herb và CUB thiếu nhãn 7.4x/10.2x), và đánh đổi Macro vs Micro (Micro D_U chỉ thắng 9/24, thua GCA-Agg+R trên IN100 và HEAD trên Herb RLCD 200e).
  4) Tương quan p-value giữa các hàng cùng tập dữ liệu và lợi ích nhỏ trên CUB cho một số luật.
  - Chốt ngắn 3-4 dòng: tóm lược giá trị thực tiễn của cổng room thích nghi (cắm được vào 6 luật) và MNG-2p-s (0.95--12.19 s không cần train lại).
  - TUYỆT ĐỐI bỏ câu cũ "Class-adaptive room remains open" và bỏ mọi mã nội bộ E1--E6B.
- **Visible marker** (`sections/05_discussion_conclusion.tex:12`): `\noindent\textbf{[TAM VIET --- Section 5 (Discussion, Limitations \& Conclusion, $\sim 0.5$ trang): xem gach dau dong trong \texttt{sections`

### 16. `tables/tab1_main_du_test.tex:46`
- TAM VIẾT (Chú thích Bảng 1, 3-5 dòng):
  - Mục 1.3 & 1.4 của PHIEU_DU_KIEN.md: 24 hàng D_U (6 tập x 4 host; BaCon trên Cars/Air/CUB dùng 5 seed, còn lại 3 seed) và 20 hàng Test quy nạp (Herbarium không có Test tách riêng).
  - Nhóm A gồm các baseline gốc KHÔNG gắn room của MNG (8 cột hiển thị; 3 baseline còn lại CW-2C, FINCH, Sparse-AvgLink không room nằm ở Bảng S1 và không làm đổi tổng thắng 18/24, +1.11 pp trên D_U).
  - HEAD của SelEx ghi n/a (SelEx không có đầu phân loại tuyến tính, logits lưu toàn 0); trung bình HEAD (dấu \dagger) tính trên 18 hàng D_U (MNG-2p-s thắng 18/18, +11.36 pp).
  - Viết tắt Best-11 ở cột Test: GA=GANC-noR, C5=CW-5C, C2=CW-2C, Av=AvgLink-noR, SA=Sparse-AvgLink-noR, GD=GDL-noR. Hai số bằng nhau sau làm tròn 1 chữ số thập phân đều in đậm.
- **Visible marker** (`tables/tab1_main_du_test.tex:51`): `\caption{\textbf{[TAM VIET: Table 1 caption --- main $D_U$ (24 settings) and strictly inductive Test (20 settings) results comparing 11 room`

### 17. `tables/tab2_room_plugin.tex:31`
- TAM VIẾT (Chú thích Bảng 2, 3-4 dòng):
  - Mục 1.2 & 3.4 của PHIEU_DU_KIEN.md: 6 luật gộp trên cùng 5C micro, cùng neo khóa, cùng 1 trần R_a từ Pass 1 của MNG^-.
  - Ghi rõ: thêm +R tăng All ở cả 6/6 luật (+1.02 đến +2.03 pp D_U; +1.22 đến +2.28 pp Test), trên 6/6 tập D_U và 5/5 tập Test (riêng CUB tăng ~0.06 pp ở AvgLink/SpAvg/GCA).
  - Ghi rõ cả 2 cách chấm: trên D_U, New theo Hungarian gần như không tăng (-0.46 đến +0.04 pp), trong khi New_kp (giữ ID Known) tăng mạnh (+4.71 đến +7.23 pp D_U; +5.71 đến +8.50 pp Test). Bản tự ước lượng room (Suite 9) ở Bảng S5.
- **Visible marker** (`tables/tab2_room_plugin.tex:35`): `\caption{\textbf{[TAM VIET: Table 2 caption --- plug-in anchor room gate across 6 merge rules on $D_U$ (24) and inductive Test (20), reporti`

### 18. `tables/tab3_dino_trans.tex:21`
- TAM VIẾT (Chú thích Bảng 3, 3-4 dòng):
  - Mục 1.9, 2 & 3.7, 3.9 của PHIEU_DU_KIEN.md: DINO ViT-B/16, Test gom cụm trực tiếp (Test_trans), dùng MNG-2p-s mặc định (KHÔNG dùng cờ balanced=True). *1 seed (cấu hình tác giả).
  - Nói rõ: trên 6 hàng này room tự nới nên MNG-2p-s sát MNG^- (-0.12 đến +0.42 pp). MNG-2p-s cao nhất 4/6 hàng; ở IN100 BaCon 100e thì GANC (80.4) & CW2 (80.4) nhỉnh hơn 2p-s (80.3), còn IN100 BaCon 200e thì CW2 (82.0) > 2p-s (81.5).
  - Số công bố BaCon-S và LTL chỉ mang tính tham chiếu (không gán giao thức chưa xác minh cho LTL). Đủ 15 phương pháp và Test quy nạp nằm ở Bảng S7.
- **Visible marker** (`tables/tab3_dino_trans.tex:25`): `\caption{\textbf{[TAM VIET: Table 3 caption --- DINO ViT-B/16 transductive Test results (Class-average All \%, default MNG-2p-s without bala`

### 19. `tables/tab4_ablation.tex:25`
- TAM VIẾT (Chú thích Bảng 4, 2-4 dòng):
  - Mục 1.7 & 3.5 của PHIEU_DU_KIEN.md: Ablation thống nhất 1 giao thức mặc định MNG-2p-s trên 54 lượt (BaCon/SimGCD/SelEx x 6 tập x 3 seed); High-IR = IN100/C100/Herb (Test: IN100/C100), FG = Cars/Air/CUB.
  - Lưu ý KHÔNG tuyên bố giữ W_aa là ý tưởng mới; chỉ nêu bỏ W_aa trong khung này giảm 7.12 / 5.09 pp trên D_U và 5.69 / 4.89 pp trên Test. Room 50/50 và 2p không s cao hơn nhẹ trên phân bố chuẩn nhưng gãy khi lệch tỷ lệ (Hình 2).
- **Visible marker** (`tables/tab4_ablation.tex:28`): `\caption{\textbf{[TAM VIET: Table 4 caption --- unified leave-one-out and room-estimator ablation under the single default MNG-2p-s protocol`

### 20. `tables/tab5_herb_200ep.tex:17`
- TAM VIẾT (Chú thích Bảng 5, 2-3 dòng):
  - Mục 1.9 & 3.3 của PHIEU_DU_KIEN.md: Herbarium 19 (683 lớp, 200 epoch, 3 seed, trung bình theo ảnh Micro All % để so với số công bố của SimGCD/CiPR/RLCD trong Liu et al. 2025).
  - Trên BaCon, MNG-2p-s đạt 59.2% Micro (ngang CiPR 59.2, vượt SimGCD 58.7, hơn GANC-5C +4.5 pp). Phải nói thẳng trên RLCD 200e: MNG-2p-s chỉ đạt 50.7% Micro, thấp hơn HEAD (57.2%) và FINCH (56.1%).
- **Visible marker** (`tables/tab5_herb_200ep.tex:20`): `\caption{\textbf{[TAM VIET: Table 5 caption --- Herbarium 19 (200 epochs, 3 seeds, image-average Micro All \%) across three hosts alongside `

### 21. `tables/tabS10_runtime_memory.tex:55`
- TAM VIẾT (Chú thích Bảng S10): Mục 1.9 của PHIEU_DU_KIEN.md (thời gian tách từng giai đoạn và đỉnh RAM/VRAM trên RTX 4050 + CPU; MNG-2p-s mất từ 0.95 s trên CUB đến 12.19 s trên Herbarium 19).
- **Visible marker** (`tables/tabS10_runtime_memory.tex:56`): `\caption{\textbf{[TAM VIET: Table S10 caption --- stage-by-stage runtime (s) and peak RAM/VRAM (MB) breakdown across four dataset scales.]}}`

### 22. `tables/tabS1_full12_du.tex:45`
- TAM VIẾT (Chú thích Table S1): đủ 12 baseline (gồm các bản gắn room R_a của MNG) + MNG^-, MNG-2p-orig, MNG-2p-s trên D_U (24 hàng). Lưu ý p_Holm tính trên 24 hàng có tương quan theo tập dữ liệu; HEAD (^\dagger) tính trên 18 hàng khác SelEx.
- **Visible marker** (`tables/tabS1_full12_du.tex:46`): `\caption{\textbf{[TAM VIET: Table S1 caption --- full 12-baseline comparison, mean ranks (13 methods), and Holm-adjusted Wilcoxon $p$-values`

### 23. `tables/tabS2_full12_test.tex:40`
- TAM VIẾT (Chú thích Table S2): đủ 12 baseline (gồm các bản gắn room R_a của MNG) + MNG^-, MNG-2p-orig, MNG-2p-s trên Test_ind (20 hàng). Lưu ý p_Holm tính trên 20 hàng có tương quan theo tập dữ liệu; HEAD (^\dagger) tính trên 15 hàng khác SelEx.
- **Visible marker** (`tables/tabS2_full12_test.tex:41`): `\caption{\textbf{[TAM VIET: Table S2 caption --- full 12-baseline comparison, mean ranks (13 methods), and Holm-adjusted Wilcoxon $p$-values`

### 24. `tables/tabS3_keep_known.tex:27`
- TAM VIẾT (Chú thích Bảng S3): Mục 1.5 của PHIEU_DU_KIEN.md (Keep-Known giữ cố định ID lớp Known 0..K-1; n/a cho 4 phương pháp không neo; HEAD ^\dagger tính trên 18/15 hàng khác SelEx).
- **Visible marker** (`tables/tabS3_keep_known.tex:28`): `\caption{\textbf{[TAM VIET: Table S3 caption --- identity-preserving Keep-Known evaluation ($\text{All}_{\text{kp}}, \text{Old}_{\text{kp}},`

### 25. `tables/tabS4_micro_all_du.tex:43`
- TAM VIẾT (Chú thích Bảng S4): Mục 3.2 & 3.3 của PHIEU_DU_KIEN.md. Nêu rõ MNG-2p-s có trung bình Micro All cao nhất (63.5) nhưng chỉ đứng đầu 9/24 hàng; GCA-Agg+R cao hơn 5.3 pp (IN100 BaCon, gần ngang Macro 75.8 vs 76.8 và cao hơn Few/uFew) và 8.3 pp (IN100 SelEx); HEAD cao hơn trên Air SimGCD (-0.5) và Herb RLCD (-6.5).
- **Visible marker** (`tables/tabS4_micro_all_du.tex:44`): `\caption{\textbf{[TAM VIET: Table S4 caption --- image-average (Micro) All accuracy (\%) on $D_U$ across 24 settings; $^\dagger$HEAD mean ov`

### 26. `tables/tabS5_self_room.tex:20`
- TAM VIẾT (Chú thích Bảng S5): Mục 1.2 của PHIEU_DU_KIEN.md (Suite 9). Mỗi luật tự tính room từ Pass 1 của chính nó: cả 5 luật kia đều tăng rõ so với noR, không luật nào vượt MNG-2p-s, và SharedR từ MNG^- thực tế nhỉnh nhẹ hơn SelfR (+0.03 đến +0.39 pp).
- **Visible marker** (`tables/tabS5_self_room.tex:21`): `\caption{\textbf{[TAM VIET: Table S5 caption --- self-estimated Pass-1 room (SelfR) versus shared $\mathrm{MNG}^-$ room (SharedR) across all`

### 27. `tables/tabS6_matched_4room.tex:18`
- TAM VIẾT (Chú thích Bảng S6): Mục 1.4 & 3.5 của PHIEU_DU_KIEN.md (Suite 8 & Suite 10). Khi so cùng kiểu room, MNG thắng AvgLink-5C 22-23/24 (+3.34 đến +4.21 pp) trên D_U và 18-19/20 (+2.94 đến +3.76 pp) trên Test. Ngược lại nếu đưa AvgLink-5C-50 (dùng tiên nghiệm 50/50) vào Nhóm A so với MNG-2p-s thì MNG-2p-s chỉ còn thắng 13/24 (+0.20) và 12/20 (+0.55).
- **Visible marker** (`tables/tabS6_matched_4room.tex:19`): `\caption{\textbf{[TAM VIET: Table S6 caption --- matched 4-room comparison between MNG and AvgLink-5C across all four hosts (including RLCD)`

### 28. `tables/tabS7_dino_full.tex:32`
- TAM VIẾT (Chú thích Bảng S7): Mục 1.9 & 3.9 của PHIEU_DU_KIEN.md (đủ 3 chế độ Test_trans, Test_ind, D_U trên DINO ViT-B/16; nêu rõ các hàng hòa trong phạm vi SD ở Test_ind).
- **Visible marker** (`tables/tabS7_dino_full.tex:33`): `\caption{\textbf{[TAM VIET: Table S7 caption --- full DINO ViT-B/16 comparison across transductive Test, inductive Test, and $D_U$.]}}`

### 29. `tables/tabS8_frozen_dinov2.tex:20`
- TAM VIẾT (Chú thích Bảng S8): Mục 1.9 & 3.8 của PHIEU_DU_KIEN.md (DINOv2 đóng băng 1 lượt/tập: MNG-2p-s trung bình cao nhất 52.08%; MNG^- hơn GANC không room +2.28 pp; nói thẳng trên IN100 đóng băng AvgLink-5C-s 84.91 và GDL 83.66 cao hơn MNG 82.65, trên C100 đóng băng GDL 74.42 > 73.28).
- **Visible marker** (`tables/tabS8_frozen_dinov2.tex:21`): `\caption{\textbf{[TAM VIET: Table S8 caption --- frozen DINOv2 embeddings across 6 benchmarks ($D_U$ Class-average All \%, 1 run per dataset`

### 30. `tables/tabS9_overflow_audit.tex:20`
- TAM VIẾT (Chú thích Bảng S9): Mục 1.6 của PHIEU_DU_KIEN.md (kiểm toán tràn room và gán lại tâm cosin: chỉ đổi 7.04% nhãn, tăng All +1.53 pp và All_kp +1.73 pp, nhiễm Known 29.9% -> 30.2%, chỉ 3.3% neo vượt R_a sau gán lại với tỷ lệ vượt 1.34x).
- **Visible marker** (`tables/tabS9_overflow_audit.tex:21`): `\caption{\textbf{[TAM VIET: Table S9 caption --- pre- vs.\ post-reassignment accuracy, Known contamination, and anchor room-overflow audit o`

### 31. `supplementary.tex:41`
- TAM VIẾT (Phụ lục A, 4-6 dòng): dẫn Bảng S1 (D_U đủ 12 baseline + hạng trung bình + Wilcoxon-Holm), Bảng S2 (Test quy nạp đủ 12 baseline), Bảng S3 (Keep-Known đầy đủ, n/a cho 4 phương pháp không neo), và Bảng S4 (Micro All trên D_U). Nhấn mạnh cảnh báo tương quan p-value và HEAD ^\dagger trên 18/15 hàng khác SelEx.
- **Visible marker** (`supplementary.tex:42`): `\noindent\textbf{[TAM VIET --- Phu luc A: dan Bang~\ref{tab:supp_full12_du}, \ref{tab:supp_full12_test}, \ref{tab:supp_keep_known}, va \ref{`

### 32. `supplementary.tex:51`
- TAM VIẾT (Phụ lục B, 4-6 dòng): dẫn Bảng S5 (Suite 9: mỗi luật tự ước lượng room từ Pass 1 của chính nó, không luật nào vượt MNG-2p-s, SharedR thực tế giúp nhẹ baseline) và Bảng S6 (Suite 8 & 10: so cùng 4 kiểu room giữa MNG và AvgLink-5C trên đủ 4 host gồm RLCD).
- **Visible marker** (`supplementary.tex:52`): `\noindent\textbf{[TAM VIET --- Phu luc B: dan Bang~\ref{tab:supp_self_room} va \ref{tab:supp_matched_4room}.]}`

### 33. `supplementary.tex:59`
- TAM VIẾT (Phụ lục C, 4-6 dòng): dẫn Bảng S7 (DINO ViT-B/16 đủ Test_trans, Test_ind, D_U) và Bảng S8 (DINOv2 đóng băng 6 tập, cả không room và có room; nói thẳng AvgLink-5C-s & GDL cao hơn trên IN100 đóng băng, GDL cao hơn trên C100 đóng băng).
- **Visible marker** (`supplementary.tex:60`): `\noindent\textbf{[TAM VIET --- Phu luc C: dan Bang~\ref{tab:supp_dino_full} va \ref{tab:supp_frozen}.]}`

### 34. `supplementary.tex:67`
- TAM VIẾT (Phụ lục D, 4-6 dòng): dẫn Bảng S9 (kiểm toán gán lại tâm cosin & tràn room R_a trên 24 hàng D_U: đổi 7.04% nhãn, tăng All +1.53 pp, chỉ 3.3% neo tràn) và Bảng S10 (thời gian tách từng pha & đỉnh RAM/VRAM: 0.95 s CUB đến 12.19 s Herbarium 19).
- **Visible marker** (`supplementary.tex:68`): `\noindent\textbf{[TAM VIET --- Phu luc D: dan Bang~\ref{tab:supp_overflow} va \ref{tab:supp_runtime}.]}`

### 35. `supplementary.tex:75`
- TAM VIẾT (Phụ lục E, 3-5 dòng): dẫn Hình S1 (từng tổ hợp riêng cho quét IR 1..200, từng cấu hình riêng cho tỷ lệ thật 0.33..17.8x, và ô riêng cho CUB tại 7.4x & 10.2x nơi n_val=0 kích hoạt fallback về MNG^- và GANC-5C nhỉnh hơn MNG-2p-s).
- **Visible marker** (`supplementary.tex:76`): `\noindent\textbf{[TAM VIET --- Phu luc E: dan Hinh~\ref{fig:supp_per_pool}.]}`

### 36. `supplementary.tex:81`
- TAM VIẾT (Chú thích Hình S1): từng tổ hợp quét IR, từng cấu hình stress-test tỷ lệ thật, và kết quả CUB BaCon (7.4x, 10.2x).
- **Visible marker** (`supplementary.tex:82`): `\caption{\textbf{[TAM VIET: Figure S1 caption --- per-pool imbalance sweeps, per-setting split-ratio curves, and CUB BaCon low-label ratios `

### 37. `supplementary.tex:88`
- TAM VIẾT (Phụ lục F, 6-8 dòng):
  - Dẫn Hình S2 (cơ chế thể tích nội bộ W_{aa}: điểm cạnh cùng lớp đuôi vs chéo lớp và ablation 3x2), Hình S3 (phân bố kích thước cụm), Hình S4 (độ nhạy siêu tham số & ước lượng số lớp \hat{C}/C), Hình S5 (Shapley 8 liên minh), Hình S6--S7 (t-SNE định tính & ca lỗi CUB), và Hình S8 (quan sát quỹ đạo huấn luyện 0..100 epoch --- lưu ý CHỈ nêu như quan sát chẩn đoán, KHÔNG kết luận nhân quả về learning rate hay giải thích DINOv2 đóng băng, và nói rõ C100 BaCon hồi phục 69.4 -> 46.8 -> 71.1).
- **Visible marker** (`supplementary.tex:90`): `\noindent\textbf{[TAM VIET --- Phu luc F: dan Hinh~\ref{fig:supp_vol}--\ref{fig:supp_traj}.]}`
- **Visible marker** (`supplementary.tex:95`): `\caption{\textbf{[TAM VIET: Figure S2 caption --- candidate edge score ratios and $3\times 2$ volume-normalization diagnostic ($W_{aa}$).]}}`
- **Visible marker** (`supplementary.tex:102`): `\caption{\textbf{[TAM VIET: Figure S3 caption --- predicted cluster size distributions versus ground truth on long-tailed benchmarks.]}}`
- **Visible marker** (`supplementary.tex:109`): `\caption{\textbf{[TAM VIET: Figure S4a caption --- hyperparameter sensitivity around defaults ($\text{MICRO}=5, \alpha=2.5, \beta=1.5, d=4$)`
- **Visible marker** (`supplementary.tex:116`): `\caption{\textbf{[TAM VIET: Figure S4b caption --- sensitivity to estimated class count $\hat{C}/C \in [0.8, 1.2]$.]}}`
- **Visible marker** (`supplementary.tex:123`): `\caption{\textbf{[TAM VIET: Figure S5 caption --- exact 8-coalition Shapley attribution over $(M, T, K)$ on $D_U$.]}}`
- **Visible marker** (`supplementary.tex:130`): `\caption{\textbf{[TAM VIET: Figure S6 caption --- qualitative t-SNE comparison on long-tailed embeddings.]}}`
- **Visible marker** (`supplementary.tex:137`): `\caption{\textbf{[TAM VIET: Figure S7 caption --- qualitative CUB-200 analysis showing rescued tail species and residual fine-grained confus`
- **Visible marker** (`supplementary.tex:144`): `\caption{\textbf{[TAM VIET: Figure S8 caption --- observational fine-tuning trajectories (epochs 0--100) across five benchmarks (diagnostic `
