# CHECKLIST

## PHẦN 1.1: LÝ THUYẾT (TRONG BÁO CÁO)

### 1.1.1. Thông tin & Chọn bài báo
- [x] **Thông tin xuất bản:** *Experiments with a New Boosting Algorithm*, tác giả (Yoav Freund, Robert E. Schapire), nơi công bố có bình duyệt (Hội nghị International Conference on Machine Learning - ICML 1996).
- [x] **Lý do chọn bài báo:** Giới thiệu thực nghiệm đầu tiên trên quy mô lớn của thuật toán kinh điển **AdaBoost** (`AdaBoost.M1` và `AdaBoost.M2`), kết hợp nhiều bộ phân loại yếu (weak learners) thành một bộ phân loại mạnh, đồng thời là nền tảng mở ra hướng cải tiến về điều chỉnh trọng số thích nghi như trong bài báo *An Adaptive Version of the Boost by Majority Algorithm* (BrownBoost).

### 1.1.2. Đọc hiểu bài báo

#### A. Bài toán và động lực nghiên cứu
- [ ] **Phát biểu bài toán:** Định nghĩa bài toán học tăng cường (Boosting) theo khung lý thuyết PAC (chuyển đổi thuật toán học yếu thành thuật toán học mạnh).
- [ ] **Động lực nghiên cứu:** Phân tích khoảng cách giữa các thuật toán Boosting lý thuyết trước đó và nhu cầu ứng dụng thực tiễn.
- [ ] **Ví dụ thực tế tự đưa ra:** Xây dựng một kịch bản thực tế kèm hình vẽ minh họa để làm rõ tầm quan trọng của bài toán và cơ chế sửa sai của Boosting.

#### B. Các hướng tiếp cận trước đó (Tối thiểu 2 phương pháp)
- **Phương pháp 1 - Thuật toán Boost-by-Majority (Freund, 1995):**
  - [ ] Trình bày *Ý tưởng cốt lõi*.
  - [ ] Phân tích *Hạn chế và hệ quả thực tế*.
- **Phương pháp 2 - Bagging (Bootstrap Aggregating - Breiman, 1996):**
  - [ ] Trình bày *Ý tưởng cốt lõi*.
  - [ ] Phân tích *Hạn chế và hệ quả thực tế*.

#### C. Đóng góp chính của bài báo
- [ ] Tổng hợp *Đóng góp Kỹ thuật* (chỉ rõ điểm mới so với phương pháp đi trước).
- [ ] Tổng hợp *Đóng góp Lý thuyết* (chỉ rõ điểm mới so với phương pháp đi trước).
- [ ] Tổng hợp *Đóng góp Thực nghiệm* (chỉ rõ điểm mới so với phương pháp đi trước).

#### D. Phương pháp đề xuất (AdaBoost.M1 & AdaBoost.M2)
- [ ] Xây dựng *Hệ thống ký hiệu thống nhất và phát biểu hình thức của bài toán*.
- [ ] Vẽ *Sơ đồ quy trình tổng thể* mô tả luồng dữ liệu từ đầu vào đến đầu ra.
- [ ] *Giải thích chi tiết từng thành phần & công thức của phương pháp* (`AdaBoost.M1` và `AdaBoost.M2`), nêu rõ chức năng, lý do cần thiết, cách hoạt động và ý nghĩa từng biến.
- [ ] Trình bày *Các tính chất lý thuyết & Diễn giải trực quan* về ý nghĩa và phạm vi áp dụng.
- [ ] Phân tích *Độ phức tạp thời gian và bộ nhớ*, so sánh với các phương pháp đi trước.
- **Tóm tắt thực nghiệm của bài báo gốc:**
  - [ ] Liệt kê và mô tả các bộ dữ liệu tác giả sử dụng.
  - [ ] Nêu rõ các độ đo đánh giá.
  - [ ] Tóm tắt quy trình đánh giá và các kết quả chính được báo cáo.
- **Liên hệ với kiến thức môn Nhập môn Học máy:**
  - [ ] Chỉ ra mối quan hệ kỹ thuật giữa phương pháp trong bài báo với các kiến thức nền tảng của môn học.
  - [ ] Phân tích những điểm bài báo mở rộng hoặc khác biệt so với cách tiếp cận cơ bản.

### 1.1.3. Đánh giá và nhận định
- [ ] Nêu *Ít nhất 2 điểm mạnh kỹ thuật* kèm lập luận và bằng chứng từ bài báo hoặc thực nghiệm.
- [ ] Chỉ ra *Ít nhất 2 hạn chế / giả định ngầm* đủ rõ để thiết kế thí nghiệm kiểm chứng.
- [ ] Đề xuất *Ít nhất 1 hướng cải tiến hoặc ứng dụng thay thế* gắn trực tiếp với hạn chế đã nêu (tích hợp ý tưởng từ bài báo *An Adaptive Version of the Boost by Majority Algorithm*).
- [ ] Trình bày *Góc nhìn của cá nhân nhóm* về tính hiệu quả và tính thực tiễn của phương pháp.

---

## PHẦN 1.2: THỰC HÀNH (TÁI LẬP THỰC NGHIỆM & MÃ NGUỒN)

### 1.2.1. Tái lập thực nghiệm

#### A. Xác định phạm vi, quy mô và cách thực hiện
- [x] **Lựa chọn phạm vi tái lập (nêu rõ và giải thích lý do trong báo cáo):** Chọn tái lập cốt lõi trên tập đại diện gồm 10–15 bộ dữ liệu tiêu biểu từ 27 bộ dữ liệu UCI của bài báo (bao gồm cả tập sạch, tập đa lớp và tập có nhiễu như *breast-cancer, iris, heart, glass, waveform, splice, letter*), kết hợp phân tích độ nhạy theo số vòng lặp $T$.
- [x] **Lựa chọn cách thực hiện:** Tự cài đặt từ đầu (from scratch) thuật toán `AdaBoost.M1`, `AdaBoost.M2`, bộ phân loại yếu `Find-Decile` (chia ngưỡng 10 phân vị trên từng đặc trưng) và `Bagging` bằng Python/NumPy, kết hợp `DecisionTreeClassifier` (Scikit-learn) làm đại diện thay thế có kiểm soát cho C4.5; tích hợp logging lên Weights & Biases.

#### B. Chuẩn bị dữ liệu & Đường ống nạp tự động (Data Pipeline)
- [x] **Tự động hóa tải dữ liệu:** Viết script tự động tải dữ liệu từ các nguồn công khai (UCI / OpenML / Scikit-learn) phục vụ thực nghiệm.
  - Hàm `load_dataset()` trong [datasets.py](../src/data/datasets.py) và [lệnh chạy](../src/README.md#chạy-từ-thư-mục-gốc-của-repo).
  - Script đã tải và nạp đủ 13 bộ từ UCI và OpenML. Các lần chạy sau đọc lại tệp nguồn từ cache.
- [x] **Tiền xử lý dữ liệu:** Thực hiện và mô tả rõ quy trình xử lý dữ liệu cho từng bộ dữ liệu.
  - [datasets.py](../src/data/datasets.py) thực hiện và [bảng dữ liệu cho báo cáo](../src/README.md#dữ-liệu-dùng-cho-báo-cáo) mô tả cách xử lý từng bộ.
  - Đã kiểm tra số mẫu, đặc trưng và lớp của cả 13 bộ. Pipeline tách `X` và `y`, bỏ ID khi có và biểu diễn giá trị thiếu bằng `None`. Khi mô hình cần điền thiếu hoặc mã hóa biến phân loại, tài liệu hướng dẫn khớp bước biến đổi trên tập train của từng lượt.

#### C. Thiết lập môi trường, Siêu tham số & Tính tái lập
- [x] **Cấu hình thực nghiệm khớp bài báo:** Thiết lập siêu tham số, số vòng lặp và quy trình đánh giá khớp với bài báo (kèm giải trình nếu có điều chỉnh quy mô).
  - `ROUNDS` và `evaluation_splits()` trong [prepare_data.py](../src/experiments/prepare_data.py), cùng [mô tả cách đánh giá](../src/README.md#cách-chia-và-đo-kết-quả).
  - Cấu hình đối chiếu chính đặt $T=100$. Hai bộ có test định sẵn dùng 20 lượt trên cùng cách chia. Các bộ còn lại dùng 10-fold cross-validation lặp 10 lần. Tài liệu ghi rõ phạm vi 12 bộ tái lập, Waveform mở rộng và các khác biệt khi đối chiếu bài báo.
- [x] **Cố định hạt giống ngẫu nhiên (Reproducibility):** Thiết lập và ghi lại danh sách `random_seed` cố định để đảm bảo kết quả có thể tái lập hoàn toàn.
  - `SEEDS` và `evaluation_splits()` trong [prepare_data.py](../src/experiments/prepare_data.py). JSON sinh tại `src/experiments/output/` lưu seed và chỉ số train/test.
  - Chạy lại cho ra 13 JSON cấu hình giống hệt lần đầu. Đã kiểm tra 1.140 lượt chia có train và test không trùng chỉ số. Khi huấn luyện, mã mô hình cần dùng seed của từng lượt để tái lập kết quả mô hình.
- [x] **Ghi nhận môi trường:** Thống kê cấu hình phần cứng, hệ điều hành, phiên bản thư viện vào file `requirements.txt` và báo cáo.
  - Đã kiểm tra pipeline trên Windows 11 x64 với Python 3.14.6, Intel Core Ultra 7 155H và 31,37 GiB RAM theo hệ điều hành. [Thông tin môi trường](../src/README.md#môi-trường-và-kiểm-tra)
  - Pipeline dùng thư viện chuẩn Python. [requirements.txt](../src/requirements.txt) ghi phiên bản đã kiểm tra và yêu cầu tối thiểu. Script xuất `environment.json` với thông tin môi trường của máy chạy.
- [ ] **Tích hợp công cụ quản lý thực nghiệm (optional):** Kết nối công cụ theo dõi thực nghiệm (như Weights & Biases) để tự động log các chỉ số và biểu đồ quá trình chạy.
  - Weights & Biases là tùy chọn và chưa được tích hợp.

### 1.2.2. Phân tích kỹ thuật từ mã nguồn
- [x] Hoàn thiện *Cài đặt thuật toán* và các mô-đun liên quan.
- [x] *Xác định và giải thích các hàm cốt lõi trong mã nguồn*, đối chiếu với mô tả và công thức trong bài báo.
- [x] *Chỉ ra các chi tiết cài đặt mà bài báo không nêu rõ* và giải thích cơ sở lý luận của nhóm.
- [x] *Phân tích tác động khi chỉnh sửa/loại bỏ thành phần (Ablation/Modification Analysis)*.

### 1.2.3. So sánh và phân tích kết quả
- **Lập bảng so sánh trực diện với kết quả bài báo:**
  - [x] Tổng hợp kết quả thực nghiệm của nhóm cạnh kết quả trong bài báo gốc và tính độ lệch tương đối.
  - [x] Tính và đối chiếu mức độ cải thiện của `AdaBoost` so với mô hình cơ sở giữa kết quả tái lập và bài báo gốc.
- **Trực quan hóa kết quả thực nghiệm:**
  - [x] Vẽ các biểu đồ phân tích kết quả tương ứng với bài báo.
- **Lý giải nguyên nhân sai khác giữa kết quả tái lập và bài báo gốc:**
  - [x] Phân tích nguyên nhân chênh lệch về số liệu trong bảng kết quả.
  - [x] Phân tích nguyên nhân khác biệt trên các biểu đồ đã vẽ.

### 1.2.4. Điểm thưởng (Bonus - Tối đa 10% tổng điểm)
*(Nhóm chọn thực hiện 1 đến 2 hướng dưới đây để lấy trọn điểm thưởng)*
- [ ] **Hướng 1 - Triển khai thuật toán cải tiến:**
  - [ ] Cài đặt thuật toán cải tiến từ bài báo *An Adaptive Version of the Boost by Majority Algorithm* (BrownBoost).
  - [ ] Thực nghiệm so sánh hiệu năng và độ ổn định giữa thuật toán cải tiến với `AdaBoost` gốc (đặc biệt trong điều kiện dữ liệu có nhiễu).
- [ ] **Hướng 2 - Thí nghiệm kiểm chứng hạn chế (Ablation & Stress-test):**
  - [ ] Thiết kế và chạy thí nghiệm kiểm chứng các hạn chế của `AdaBoost` đã nêu ở Mục 1.1.3 (ví dụ: thử nghiệm với dữ liệu nhiễu nhãn hoặc khảo sát độ nhạy siêu tham số / năng lực của weak learner).
- [ ] **Hướng 3 - Mở rộng trên bộ dữ liệu mới ngoài bài báo:**
  - [ ] Áp dụng, đánh giá và phân tích trực quan hoạt động của `AdaBoost` trên một bộ dữ liệu mới ngoài bài báo gốc.

---

## PHẦN 1.3: VIDEO TRỰC QUAN HÓA MANIM (CHỜ BỔ SUNG)
- [ ] *(Chừa chỗ cho checklist Phần 1.3: Kịch bản Manim, Animation, Hậu kỳ & Đăng tải)*

---

## PHẦN 2: HOÀN THIỆN BÁO CÁO & NỘP BÀI (CHỜ BỔ SUNG)
- [ ] *(Chừa chỗ cho checklist Phân công nhiệm vụ, Khai báo AI, Đóng gói & Nộp Moodle)*
