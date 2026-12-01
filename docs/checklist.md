# CHECKLIST

## PHẦN 1.1: LÝ THUYẾT (TRONG BÁO CÁO)

### 1.1.1. Thông tin & Chọn bài báo
- [x] **Thông tin xuất bản:** *Experiments with a New Boosting Algorithm*, tác giả (Yoav Freund, Robert E. Schapire), nơi công bố có bình duyệt (Hội nghị International Conference on Machine Learning - ICML 1996).
- [x] **Lý do chọn bài báo:** Giới thiệu thực nghiệm đầu tiên trên quy mô lớn của thuật toán kinh điển **AdaBoost** (`AdaBoost.M1` và `AdaBoost.M2`), kết hợp nhiều bộ phân loại yếu (weak learners) thành một bộ phân loại mạnh, đồng thời là nền tảng mở ra hướng cải tiến về điều chỉnh trọng số thích nghi như trong bài báo *An Adaptive Version of the Boost by Majority Algorithm* (BrownBoost).

### 1.1.2. Đọc hiểu bài báo

#### A. Bài toán và động lực nghiên cứu
- [x] **Phát biểu bài toán:** Định nghĩa bài toán học tăng cường (Boosting) theo khung lý thuyết PAC (chuyển đổi thuật toán học yếu thành thuật toán học mạnh).
- [x] **Động lực nghiên cứu:** Phân tích khoảng cách giữa các thuật toán Boosting lý thuyết trước đó và nhu cầu ứng dụng thực tiễn.
- [x] **Ví dụ thực tế tự đưa ra:** Xây dựng một kịch bản thực tế kèm hình vẽ minh họa để làm rõ tầm quan trọng của bài toán và cơ chế sửa sai của Boosting.

#### B. Các hướng tiếp cận trước đó (Tối thiểu 2 phương pháp)
- **Phương pháp 1 - Thuật toán Boost-by-Majority (Freund, 1995):**
  - [x] Trình bày *Ý tưởng cốt lõi*.
  - [x] Phân tích *Hạn chế và hệ quả thực tế*.
- **Phương pháp 2 - Bagging (Bootstrap Aggregating - Breiman, 1996):**
  - [x] Trình bày *Ý tưởng cốt lõi*.
  - [x] Phân tích *Hạn chế và hệ quả thực tế*.

#### C. Đóng góp chính của bài báo
- [x] Tổng hợp *Đóng góp Kỹ thuật* (chỉ rõ điểm mới so với phương pháp đi trước).
- [x] Tổng hợp *Đóng góp Lý thuyết* (chỉ rõ điểm mới so với phương pháp đi trước).
- [x] Tổng hợp *Đóng góp Thực nghiệm* (chỉ rõ điểm mới so với phương pháp đi trước).

#### D. Phương pháp đề xuất (AdaBoost.M1 & AdaBoost.M2)
- [x] Xây dựng *Hệ thống ký hiệu thống nhất và phát biểu hình thức của bài toán*.
- [x] Vẽ *Sơ đồ quy trình tổng thể* mô tả luồng dữ liệu từ đầu vào đến đầu ra.
- [x] *Giải thích chi tiết từng thành phần & công thức của phương pháp* (`AdaBoost.M1` và `AdaBoost.M2`), nêu rõ chức năng, lý do cần thiết, cách hoạt động và ý nghĩa từng biến.
- [x] Trình bày *Các tính chất lý thuyết & Diễn giải trực quan* về ý nghĩa và phạm vi áp dụng.
- [x] Phân tích *Độ phức tạp thời gian và bộ nhớ*, so sánh với các phương pháp đi trước.
- **Tóm tắt thực nghiệm của bài báo gốc:**
  - [x] Liệt kê và mô tả các bộ dữ liệu tác giả sử dụng.
  - [x] Nêu rõ các độ đo đánh giá.
  - [x] Tóm tắt quy trình đánh giá và các kết quả chính được báo cáo.
- **Liên hệ với kiến thức môn Nhập môn Học máy:**
  - [x] Chỉ ra mối quan hệ kỹ thuật giữa phương pháp trong bài báo với các kiến thức nền tảng của môn học.
  - [x] Phân tích những điểm bài báo mở rộng hoặc khác biệt so với cách tiếp cận cơ bản.

### 1.1.3. Đánh giá và nhận định
- [x] Nêu *Ít nhất 2 điểm mạnh kỹ thuật* kèm lập luận và bằng chứng từ bài báo hoặc thực nghiệm.
- [x] Chỉ ra *Ít nhất 2 hạn chế / giả định ngầm* đủ rõ để thiết kế thí nghiệm kiểm chứng.
- [x] Đề xuất *Ít nhất 1 hướng cải tiến hoặc ứng dụng thay thế* gắn trực tiếp với hạn chế đã nêu (tích hợp ý tưởng từ bài báo *An Adaptive Version of the Boost by Majority Algorithm*).
- [x] Trình bày *Góc nhìn của cá nhân nhóm* về tính hiệu quả và tính thực tiễn của phương pháp.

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

## PHẦN 1.3: VIDEO TRỰC QUAN HÓA MANIM

*Yêu cầu gốc: [Đề đồ án, Mục 1.3 và Mục 2](ML%20-%20Course%20Project.md). Video chiếm **40%** điểm, mã nguồn (gồm cả mã Manim) chiếm **20%**. Thực hiện theo thứ tự A → G.*

**Ràng buộc bắt buộc:** dài 5–10 phút, dựng bằng Manim, tối thiểu 1080p, có thuyết minh, phụ đề xuyên suốt, hình ảnh tự dựng, trích dẫn trên màn hình, đăng công khai kèm hashtag.

**Quyết định của nhóm:**
- **Ngôn ngữ:** Tiếng Anh, vì đề cho nhóm tự chọn ngôn ngữ thuyết minh (Mục 1.3).
- **Thuyết minh:** Dùng AI Voice; nếu khó thực hiện thì chuyển sang tự thu âm (voiceover).
- **Nền tảng:** YouTube, khung hình ngang 16:9 (1920×1080).
- **Ký hiệu:** Đã thống nhất với báo cáo.

### A. Thiết lập môi trường & Cấu trúc mã nguồn
- [x] **Tạo thư mục `manim/`** theo cấu trúc trong [README](../README.md#cấu-trúc-dự-án): `scenes/`, `assets/`, `media/`, `manim.cfg`, `README.md`.
  - Hướng dẫn cài đặt và render: [manim/README.md](../manim/README.md). Thư mục `media/` do Manim tự tạo khi render.
- [x] **Môi trường ảo & thư viện:** Cài Manim Community trong môi trường ảo, ghi phiên bản vào `manim/requirements.txt`; ghi rõ các phần mềm hệ thống cần cài thêm (ví dụ: LaTeX cho công thức).
  - Manim 0.22.1 trong `.venv` ở thư mục gốc. README ghi cách cài LaTeX cho Debian/Ubuntu, Windows và macOS; không cần FFmpeg riêng.
- [x] **Cấu hình render:** Đặt 1920×1080 (16:9, cho YouTube) và số khung hình/giây trong `manim.cfg`.
  - 1920×1080, 60 fps. Bản nháp dùng cờ `-ql`.
- [x] **Bỏ qua tệp sinh tự động:** Thêm `manim/media/` vào `.gitignore`.
- [x] **Chạy thử:** Render một scene mẫu có chữ và công thức để kiểm tra font và LaTeX.
  - [x] `TextCheck` (chữ và hình): đã render ra video 1920×1080, 60 fps.
  - [x] `FormulaCheck` (công thức): Cài theo [manim/README.md](../manim/README.md#cài-đặt) rồi chạy lại.

### B. Kịch bản & Storyboard
- [x] **Chọn ngôn ngữ thuyết minh:** Tiếng Anh (xem quyết định của nhóm ở trên).
- [ ] **Chốt thông điệp chính:** Một câu tóm tắt ý tưởng cốt lõi: nhiều bộ phân loại yếu, mỗi bộ tập trung vào lỗi của các bộ trước, bỏ phiếu có trọng số thành bộ phân loại mạnh.
- [ ] **Viết lời thoại** theo từng scene, thời lượng dự kiến khoảng 9 phút (xem Mục D).
- [ ] **Vẽ storyboard:** Mỗi đoạn lời thoại ứng với hình ảnh, chuyển động và nguồn cần trích dẫn.
- [x] **Thống nhất ký hiệu với báo cáo** (Mục 1.1.2 D): $D_t$, $h_t$, $\epsilon_t$, $\beta_t$, $T$. Nhóm đã thống nhất.
- [ ] **Cả nhóm duyệt kịch bản** trước khi bắt đầu viết mã.

### C. Thành phần dùng chung
- [ ] **Phong cách tối giản (tinh thần 3Blue1Brown):** Thống nhất bảng màu, font, cỡ chữ; mỗi màu giữ một ý nghĩa trong suốt video; hạn chế chữ trên màn hình.
- [ ] **Mô-đun dùng chung:** Điểm dữ liệu 2D có kích thước theo trọng số $D_t(i)$, đường chia của decision stump, thanh trọng số phiếu bầu, nhãn trích dẫn nguồn, vùng an toàn cho phụ đề.
- [ ] **Dữ liệu minh họa tái lập được:** Tự tạo bộ điểm 2D với seed cố định; tính $\epsilon_t$, $\beta_t$, $D_t$ bằng mã (có thể dùng lại [src/models/](../src/models/)), không nhập tay.

### D. Dựng scene (mỗi scene một tệp trong `manim/scenes/`)
- [ ] **Scene 1 - Bài toán & động lực (~1:00):** Ví dụ thực tế tự đưa ra (cùng ví dụ trong báo cáo); câu hỏi PAC: có thể biến bộ học yếu thành bộ học mạnh không?
- [ ] **Scene 2 - Hướng tiếp cận trước đó (~1:00):** Boost-by-Majority và Bagging: ý tưởng cốt lõi, hạn chế.
- [ ] **Scene 3 - AdaBoost.M1 (~2:30, trọng tâm):** Chạy từng vòng trên không gian đặc trưng 2D: stump chia dữ liệu, tính $\epsilon_t$, điểm sai tăng trọng số tương đối, tính $\beta_t = \epsilon_t / (1 - \epsilon_t)$, cộng phiếu $\log(1/\beta_t)$, biên quyết định kết hợp thay đổi dần.
- [ ] **Scene 4 - Bảo đảm lý thuyết (~0:45):** Minh họa cận trên lỗi huấn luyện $\prod_t \sqrt{1 - 4\gamma_t^2}$ với $\gamma_t = 1/2 - \epsilon_t$ giảm theo số vòng, nêu rõ điều kiện áp dụng.
- [ ] **Scene 5 - AdaBoost.M2 (~1:15):** Vì sao điều kiện $\epsilon_t < 1/2$ khó đạt khi nhiều lớp; ma trận trọng số trên cặp (mẫu, nhãn sai) và pseudo-loss.
- [ ] **Scene 6 - Thực nghiệm (~1:15):** Vẽ lại biểu đồ bằng Manim từ [results_summary.json](../report/results_summary.json): AdaBoost so với bộ học đơn và Bagging; kết quả nhóm cạnh kết quả bài báo.
- [ ] **Scene 7 - Hạn chế & kết luận (~0:45):** Độ nhạy với nhiễu, gợi mở BrownBoost, tóm tắt ý tưởng chính.
- [ ] **Scene 8 - Tài liệu tham khảo (~0:20):** Danh mục nguồn ở cuối video (hoặc trong phần mô tả khi đăng).

### E. Thuyết minh, Phụ đề & Âm thanh
- [ ] **Thuyết minh bằng AI Voice (tiếng Anh):** Chọn công cụ và giọng đọc, ghi nguồn và điều khoản sử dụng; giọng tự nhiên, rõ ràng, khớp nhịp hình ảnh. Nếu khó thực hiện, chuyển sang tự thu âm.
- [ ] **Đồng bộ:** Căn thời lượng animation theo lời thoại (tạo âm thanh trước rồi căn theo, hoặc dùng plugin `manim-voiceover`).
- [ ] **Phụ đề xuyên suốt (bắt buộc):** Khớp lời thoại, đúng chính tả, không che hình; nhúng vào video hoặc đăng kèm tệp `.srt`.
- [ ] **Nhạc nền (khuyến khích):** Dùng nhạc được phép sử dụng, ghi nguồn; âm lượng không lấn lời thuyết minh.

### F. Hậu kỳ & Kiểm tra chất lượng
- [ ] **Ghép video:** Nối scene, ghép âm thanh và phụ đề, xuất bản cuối tối thiểu 1080p.
- [ ] **Thời lượng:** Bản cuối nằm trong 5–10 phút.
- [ ] **Chính xác học thuật:** Đối chiếu công thức với bài báo và số liệu với tệp kết quả. Khi so sánh cây quyết định với C4.5, nêu rõ `ccp_alpha` được chọn dựa trên lỗi kiểm thử.
- [ ] **Hình ảnh & trích dẫn:** Mọi hình do nhóm tự dựng, không chèn hình từ bài báo; nguồn hiện trên màn hình đúng lúc sử dụng.
- [ ] **Xem duyệt:** Cả nhóm xem toàn bộ trên máy tính và điện thoại: chữ đọc được, âm thanh rõ, phụ đề đúng.

### G. Đăng tải & Bàn giao mã nguồn
- [ ] **Đăng công khai trên YouTube** (chế độ Public), ghi danh mục tài liệu tham khảo trong phần mô tả, kèm hashtag bắt buộc `#fithcmus #machinelearning #ai #ml`.
- [ ] **Kiểm tra liên kết** ở chế độ ẩn danh và lưu đường dẫn video vào [README](../README.md) để nộp Moodle.
- [ ] **Mã Manim chạy được:** `manim/README.md` ghi cách cài đặt và lệnh render toàn bộ scene; thử lại từ môi trường sạch.
- [ ] **Khai báo AI:** Ghi lại công cụ AI đã dùng (viết mã, kịch bản, giọng đọc) và mục đích, để đưa vào báo cáo.

---

## PHẦN 2: HOÀN THIỆN BÁO CÁO & NỘP BÀI (CHỜ BỔ SUNG)
- [ ] *(Chừa chỗ cho checklist Phân công nhiệm vụ, Khai báo AI, Đóng gói & Nộp Moodle)*
