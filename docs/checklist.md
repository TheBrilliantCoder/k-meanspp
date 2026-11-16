# CHECKLIST

## PHẦN 1.1: LÝ THUYẾT (TRONG BÁO CÁO)

### 1.1.1. Thông tin & Chọn bài báo
- [x] **Thông tin xuất bản:** *k-means++: The Advantages of Careful Seeding*, tác giả (David Arthur, Sergei Vassilvitskii), nơi công bố có bình duyệt (Hội nghị ACM-SIAM Symposium on Discrete Algorithms - SODA 2007).
- [x] **Lý do chọn bài báo:** Mở rộng trực tiếp từ thuật toán phân cụm cơ bản K-Means, giải quyết điểm yếu cốt lõi về khởi tạo tâm cụm, vừa có chứng minh toán học đẹp mắt vừa dễ trực quan hóa bằng Manim.

### 1.1.2. Đọc hiểu bài báo

#### A. Bài toán và động lực nghiên cứu
- [ ] **Phát biểu bài toán:** Định nghĩa bài toán phân cụm K-Means và nêu rõ tính chất NP-hard của bài toán tối ưu toàn cục.
- [ ] **Động lực nghiên cứu:** Giải thích cách giải chuẩn bằng thuật toán Lloyd, tốc độ hội tụ cục bộ nhanh nhưng dễ rơi vào cực trị địa phương rất tệ.
- [ ] **Ví dụ thực tế tự đưa ra:** Xây dựng 1 kịch bản thực tế có hình vẽ minh họa (ví dụ: phân khúc khách hàng hoặc chọn vị trí đặt $k$ trạm phát sóng/kho hàng) nơi khởi tạo ngẫu nhiên của K-Means truyền thống chọn nhầm 2 tâm nằm sát nhau trong cùng 1 cụm, dẫn đến chia đôi 1 cụm tự nhiên và gộp 2 cụm ở xa làm một.

#### B. Các hướng tiếp cận trước đó (Tối thiểu 2 phương pháp)
- **Phương pháp 1 - Thuật toán K-Means chuẩn (Lloyd's algorithm với khởi tạo ngẫu nhiên đều):**
  - [ ] *Ý tưởng cốt lõi*.
  - [ ] *Hạn chế và hệ quả thực tế*.
- **Phương pháp 2 - Khởi tạo xa nhất trước (Gonzalez's Furthest-First Traversal / $k$-center seeding) hoặc Phương pháp xấp xỉ đa thức (PTAS của Matousek / Kanungo et al.):**
  - [ ] *Ý tưởng cốt lõi*.
  - [ ] *Hạn chế và hệ quả thực tế*.

#### C. Đóng góp chính của bài báo
- [ ] *Đóng góp Kỹ thuật*.
- [ ] *Đóng góp Lý thuyết*.
- [ ] *Đóng góp Thực nghiệm*.

*Note: Với mỗi đóng góp, chỉ rõ điểm mới khi so sánh với các phương pháp đi trước.*

#### D. Phương pháp đề xuất (k-means++)
- [ ] *Hệ thống ký hiệu và phát biểu hình thức của bài toán*.
- [ ] *Sơ đồ quy trình tổng thể*.
- [ ] *Giải thích chi tiết từng thành phần & công thức của phương pháp* - thành phần đó làm gì, vì sao phương pháp cần nó, và nó hoạt động chính xác như thế nào; các công thức quan trọng phải được giải thích ý nghĩa của từng biến.
- [ ] *Các tính chất lý thuyết & Diễn giải trực quan* - diễn giải trực quan về ý nghĩa và phạm vi áp dụng; không bắt buộc trình bày lại chứng minh chi tiết.
- [ ] *Độ phức tạp thời gian và bộ nhớ*.
- **Tóm tắt thực nghiệm của bài báo gốc:**
  - [ ] 4 bộ dữ liệu tác giả sử dụng.
  - [ ] Độ đo đánh giá.
  - [ ] Quy trình đánh giá.
- **Liên hệ với kiến thức môn Nhập môn Học máy:**
  - [ ] Chỉ ra mối quan hệ kỹ thuật giữa phương pháp trong bài báo và các kiến thức nền tảng của môn Nhập môn học máy (ví dụ như hàm mất mát, chính quy hóa, sự đánh đổi giữa độ chệch và phương sai, tối ưu hóa bằng gradient, v.v...),
  - [ ] Phân tích những điểm bài báo mở rộng hoặc khác biệt so với cách tiếp cận cơ bản.

### 1.1.3. Đánh giá và nhận định
- [ ] *Ít nhất 2 điểm mạnh kỹ thuật* - kèm bằng chứng mà có thể lấy từ bài báo hoặc do nhóm tự chứng minh.
- [ ] *Ít nhất 2 hạn chế / giả định ngầm (đủ rõ để thiết kế thí nghiệm kiểm chứng)*
- [ ] *Ít nhất 1 hướng cải tiến hoặc ứng dụng thay thế* - cải tiến phải gắn với 1 hạn chế đã nêu ở trên.
- [ ] *Đưa ra góc nhìn của cá nhân nhóm về tính hiệu quả hoặc tính thực tiễn của phương pháp*.

---

## PHẦN 1.2: THỰC HÀNH (TÁI LẬP THỰC NGHIỆM & MÃ NGUỒN)

### 1.2.1. Tái lập thực nghiệm

#### A. Xác định phạm vi, quy mô và cách thực hiện
- [x] **Lựa chọn phạm vi tái lập (nêu rõ và giải thích lý do trong báo cáo):** nên chọn toàn phần vì dataset dễ kiếm.
- [x] **Lựa chọn cách thực hiện:** nên tự cài đặt bằng Python để dễ tích hợp vẽ biểu đồ và log lên Weights & Biases.

#### B. Chuẩn bị dữ liệu & Đường ống nạp tự động (Data Pipeline)
- [ ] **Tự động hóa tải dữ liệu:** viết script tự động tải dữ liệu từ UCI Machine Learning Repository / Kaggle / Hugging Face (hoặc hàm sinh dữ liệu tự động) mà được đề cập trong bài báo.
- [ ] **Tiền xử lý dữ liệu:** ghi rõ cách xử lý các xử lý từng bộ dữ liệu.

#### C. Thiết lập môi trường, Siêu tham số & Tính tái lập
- [ ] **Cấu hình thực nghiệm khớp bài báo:** số cụm, số lần lặp, điều kiện dừng vòng lặp.
- [ ] **Cố định hạt giống ngẫu nhiên (Reproducibility):** Thiết lập và ghi rõ danh sách n `random_seed` cố định (ví dụ: `seeds = [42, 43, ..., 61]`) cho n lần chạy để bất kỳ ai chạy lại cũng ra kết quả y hệt.
- [ ] **Ghi nhận môi trường:** liệt kê chi tiết CPU/RAM/GPU, hệ điều hành, phiên bản Python, NumPy, Scikit-learn, SciPy trong file `requirements.txt` và trong báo cáo.
- [ ] **Tích hợp công cụ quản lý thực nghiệm (optional):** kết nối **Weights & Biases** để tự động log giá trị hàm thế năng $\phi$ theo từng vòng lặp Lloyd, số vòng lặp hội tụ, thời gian chạy và xuất biểu đồ trực tiếp lên dashboard.

### 1.2.2. Phân tích kỹ thuật từ mã nguồn
- [ ] *Cài đặt thuật toán*.
- [ ] *Xác định và giải thích các hàm cốt lõi trong mã nguồn*
- [ ] *Chỉ ra các chi tiết cài đặt mà bài báo không nêu rõ*
- [ ] *Phân tích tác động khi chỉnh sửa/loại bỏ thành phần (Ablation/Modification Analysis)*

### 1.2.3. So sánh và phân tích kết quả
- **Lập bảng so sánh trực diện với kết quả bài báo:**
  - [ ] So sánh các chỉ số của nhóm với của bài báo được đề cập trong phần thực nghiệm.
  - [ ] Tính **Mức độ cải thiện phần trăm (% improvement)** của `k-means++` so với `k-means` trên kết quả tái lập của nhóm, đặt cạnh mức % cải thiện mà tác giả công bố, kèm độ lệch tương đối.
- **Trực quan hóa kết quả thực nghiệm:**
  - [ ] Vẽ plot như trong thực nghiệm của bài báo.
- **Lý giải nguyên nhân sai khác giữa kết quả tái lập và bài báo gốc:**
  - [ ] Lý giải khác biệt về chỉ số trong bảng so với bài báo gốc.
  - [ ] Lý giải khác biệt về plot đã vẽ so với bài báo.

### 1.2.4. Điểm thưởng (Bonus - Tối đa 10% tổng điểm)
*(Nhóm chọn thực hiện 1 đến 2 hướng dưới đây để lấy trọn điểm thưởng)*
- [ ] **Hướng 1 - Thí nghiệm kiểm chứng hạn chế (Ablation & Stress-test):**
  - [ ] *Thí nghiệm độ nhạy với ngoại lai (Outlier sensitivity):* Chèn thêm $1\% - 2\%$ điểm nhiễu nằm rất xa vào bộ dữ liệu *Norm25*, chứng minh bằng số liệu rằng xác suất $D(x)^2$ bị hút vào các điểm nhiễu này làm hỏng chất lượng khởi tạo, và thử nghiệm giải pháp cắt ngưỡng (clipping) hoặc dùng số mũ $p < 2$.
  - [ ] *Khảo sát phổ số mũ $D(x)^p$:* Chạy thực nghiệm với $p \in \{0, 0.5, 1, 2, 4, \infty\}$ để chứng minh thực nghiệm vì sao $p=2$ là điểm cân bằng tối ưu.
- [ ] **Hướng 2 - Mở rộng trên bộ dữ liệu mới ngoài bài báo:**
  - [ ] Áp dụng `k-means++` cho bài toán **Nén ảnh / Lượng tử hóa màu (Image Color Quantization)** hoặc phân cụm dữ liệu **MNIST / Fashion-MNIST**, hiển thị trực quan hình ảnh trước và sau phân cụm.
- [ ] **Hướng 3 - Triển khai thuật toán cải tiến:**
  - [ ] Cài đặt thêm biến thể **Greedy k-means++** (thử $\ell = 2 + \lfloor \ln k \rfloor$ ứng viên mỗi bước) hoặc **Scalable k-means++ (`k-means||`)** để giải quyết hạn chế tuần tự khi $k$ lớn, so sánh thời gian chạy và hàm mục tiêu $\phi$ với `k-means++` gốc.

---

## PHẦN 1.3: VIDEO TRỰC QUAN HÓA MANIM (CHỜ BỔ SUNG)
- [ ] *(Chừa chỗ cho checklist Phần 1.3: Kịch bản Manim, Animation, Hậu kỳ & Đăng tải)*

---

## PHẦN 2: HOÀN THIỆN BÁO CÁO & NỘP BÀI (CHỜ BỔ SUNG)
- [ ] *(Chừa chỗ cho checklist Phân công nhiệm vụ, Khai báo AI, Đóng gói & Nộp Moodle)*
