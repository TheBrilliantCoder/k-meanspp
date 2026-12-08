# PHẦN 1.2.2 & 1.2.3 — PHÂN TÍCH KỸ THUẬT TỪ MÃ NGUỒN, SO SÁNH VÀ PHÂN TÍCH KẾT QUẢ

*Người thực hiện: 21127300 (dựa trên pipeline dữ liệu và giao thức đánh giá của 24127231)*  
*Bài báo đối chiếu: Yoav Freund & Robert E. Schapire (1996), "Experiments with a New Boosting Algorithm", ICML 1996.*

---

## 1.2.2. Phân tích kỹ thuật từ mã nguồn

### 1. Kiến trúc mô-đun và các hàm cốt lõi đối chiếu với bài báo

Mã nguồn thực nghiệm được tổ chức theo cấu trúc mô-đun trong thư mục `src/`, tách biệt rõ dữ liệu (`src/data/`), mô hình học máy cài đặt từ đầu (`src/models/`), tiện ích đo lường & trực quan hóa (`src/utils/`) và kịch bản chạy thực nghiệm (`src/experiments/`).

| Thành phần trong bài báo (Freund & Schapire, 1996) | Tệp & Lớp / Hàm trong mã nguồn | Đối chiếu công thức và vai trò |
|---|---|---|
| **AdaBoost.M1** (Hình 1, tr. 2) | `src/models/adaboost.py` → `AdaBoostM1.fit()`, `staged_predict_indices()` | Khởi tạo $D_1(i) = 1/m$; tính lỗi có trọng số $\epsilon_t = \sum_{i: h_t(x_i) \neq y_i} D_t(i)$; dừng sớm nếu $\epsilon_t \ge 1/2$; tính $\beta_t = \epsilon_t / (1 - \epsilon_t)$; cập nhật $D_{t+1}(i) = \frac{D_t(i)}{Z_t}\beta_t^{\mathbb{I}[h_t(x_i)=y_i]}$; dự đoán cuối $h_{\text{fin}}(x) = \arg\max_{y \in Y} \sum_{t: h_t(x)=y} \log(1/\beta_t)$. |
| **AdaBoost.M2** (Hình 2, tr. 3) | `src/models/adaboost.py` → `AdaBoostM2.fit()`, `staged_predict_indices()` | Duy trì phân bố nhãn sai $D_t(i, y)$ trên tập $B = \{(i, y) : y \neq y_i\}$ với $D_1(i,y) = 1/(m(k-1))$; tính pseudo-loss $\epsilon_t = \frac{1}{2}\sum_{(i,y)\in B} D_t(i, y)(1 - h_t(x_i, y_i) + h_t(x_i, y))$; cập nhật $D_{t+1}(i,y) = \frac{D_t(i,y)}{Z_t}\beta_t^{\frac{1}{2}(1+h_t(x_i,y_i)-h_t(x_i,y))}$; dự đoán $h_{\text{fin}}(x) = \arg\max_y \sum_{t=1}^T \log(1/\beta_t) h_t(x, y)$. |
| **Cận trên lý thuyết** (Định lý 1 & 2, tr. 3–4) | `AdaBoostM1.theory_bounds_`, `AdaBoostM2.theory_bounds_` | Theo dõi tích lũy $\prod_{t=1}^T \sqrt{1 - 4\gamma_t^2}$ (M1) và $(k-1)\prod_{t=1}^T \sqrt{1 - 4\gamma_t^2}$ (M2) với $\gamma_t = 1/2 - \epsilon_t$ để đối chiếu với lỗi huấn luyện thực tế theo số vòng $T$. |
| **FindAttrTest → Find-Decile** (Mục 3.1, tr. 4–5) | `src/models/find_decile.py` → `FeatureTable`, `FindDecile.fit_error()`, `FindDecile.fit_pseudoloss()` | Biến thể kiểm soát của `FindAttrTest`: với mỗi đặc trưng $a$ và ngưỡng/giá trị $v$, định tuyến mẫu vào 3 nhánh $(p_0, p_1, p_?)$ (nhánh riêng $p_?$ cho giá trị thiếu `None`). Đặc trưng liên tục chia theo 9 ngưỡng thập phân vị (10%–90%) khớp trên tập huấn luyện; đặc trưng phân loại xét từng giá trị $x_a = v$. |
| **Tối ưu hóa vector hóa Pseudo-loss** | `FindDecile.fit_pseudoloss()` | Khai thác tính tuyến tính của pseudo-loss theo vector mức độ hợp lý $p_b \in [0, 1]^k$: đặt ma trận biên dấu $R_{i, y_i} = \sum_{y\neq y_i} D_t(i, y)$ và $R_{i, c} = -D_t(i, c)$ ($c \neq y_i$). Khi đó nghiệm tối ưu trên mỗi nhánh $b \in \{0, 1, ?\}$ có dạng đóng $p_b[c] = \mathbb{I}[\sum_{i\in S_b} R_{i,c} > 0]$ và $\epsilon_t = \frac{1}{2}\bigl(1 - \sum_b \sum_c \max(0, \sum_{i\in S_b} R_{i,c})\bigr)$. Nhờ cộng dồn (`np.add.at` + `np.cumsum`), mỗi vòng chạy trên 16.000 mẫu × 26 lớp (`letter-recognit`) chỉ tốn vài mili-giây. |
| **Bagging (Error & Pseudo-loss)** (Mục 3.2, tr. 5–6) | `src/models/bagging.py` → `BaggingClassifierScratch.fit()` | Lấy mẫu bootstrap có hoàn lại kích thước $m$ (chế độ lỗi thường) hoặc $|B| = m(k-1)$ cặp nhãn sai (chế độ pseudo-loss); tổng hợp bằng bỏ phiếu đồng đều $\arg\max_y \sum_{t=1}^T \mathbb{I}[h_t(x)=y]$ hoặc $\arg\max_y \sum_{t=1}^T h_t(x, y)$. |
| **Đại diện thay thế C4.5** (Mục 3.1, tr. 5) | `src/models/decision_tree_wrapper.py` → `TrainOnlyPreprocessor`, `PrunedDecisionTree` | Sử dụng `DecisionTreeClassifier(criterion="entropy", ccp_alpha=0.0005)` kết hợp lấy mẫu lại (`resampling`) trong AdaBoost.M1 tương tự cách tác giả dùng C4.5 có tỉa cành. |

---

### 2. Các chi tiết cài đặt mà bài báo không nêu rõ và cơ sở lý luận của nhóm

Bài báo gốc (ICML 1996) trình bày thuật toán ở mức mã giả và lược bỏ nhiều chi tiết kỹ thuật biên khi triển khai thực tế. Nhóm đã xác định và chuẩn hóa 6 quyết định cài đặt sau:

1. **Xử lý trường hợp biên $\epsilon_t = 0$ (bộ học yếu hoàn hảo trên tập huấn luyện):**
   - *Vấn đề:* Trong Hình 1 và Hình 2, khi $\epsilon_t = 0$ thì $\beta_t = 0$, dẫn đến $\log(1/\beta_t) = +\infty$ và hệ số chuẩn hóa $Z_t = 0$ (chia cho 0).
   - *Giải pháp của nhóm:* Chặn dưới $\epsilon_t$ bằng `EPS_CLIP = 1e-10` để tính trọng số hữu hạn $\alpha_t = \log((1 - 10^{-10})/10^{-10}) \approx 23.03$ và kết thúc vòng lặp vì giả thuyết đơn lẻ đó đã phân loại đúng toàn bộ phân bố $D_t$ (chủ yếu xuất hiện với cây quyết định trên `iris`, `hypothyroid`, `splice`).
2. **Điều kiện dừng khi $\epsilon_t = 1/2$ và trường hợp dừng ngay ở vòng $t = 1$:**
   - *Vấn đề:* Hình 1 chỉ ghi `If \epsilon_t > 1/2, abort`, nhưng khi $\epsilon_t = 1/2$ thì $\beta_t = 1$, $\log(1/\beta_t) = 0$ và $D_{t+1} = D_t$ khiến thuật toán lặp vô ích. Ngoài ra, trên các tập nhiều lớp (`glass`, `audiology.stand`, `satimage`, `letter-recognit`), `Find-Decile` ở vòng $t=1$ của AdaBoost.M1 có lỗi $\epsilon_1 > 0.5$ (do một ngưỡng đơn chỉ gán tối đa 2–3 nhãn), nếu đặt $T = t - 1 = 0$ thì tập hợp mô hình sẽ rỗng.
   - *Giải pháp của nhóm:* Dừng khi $\epsilon_t \ge 0.5 - 10^{-12}$; nếu xảy ra ngay tại $t = 1$, giữ lại $h_1$ với trọng số $1.0$ để bảo toàn hành vi dự đoán bằng bộ học yếu đơn lẻ (khớp hoàn toàn với Bảng 2 bài báo, nơi `FindAttrTest M1` bằng đúng `FindAttrTest –` trên `audiology.stand`, `satimage`, `letter-recognit`).
3. **Giá trị $p_b[c]$ khi biên dấu bằng 0 trong `AdaBoost.M2`:**
   - *Vấn đề:* Khi $W_{\text{right}}(b, c) = W_{\text{wrong}}(b, c)$ (ví dụ nhánh trống hoặc cân bằng tuyệt đối), mọi giá trị $p_b[c] \in [0, 1]$ cho cùng pseudo-loss.
   - *Giải pháp của nhóm:* Gán $p_b[c] = 0.5$ (phỏng đoán ngẫu nhiên trung lập) thay vì ép về 0 hay 1 để tránh thiên lệch nhãn trong bỏ phiếu tổng hợp.
4. **Hiệu chỉnh ngưỡng tỉa cành cho `DecisionTreeClassifier` thay thế C4.5:**
   - *Vấn đề:* C4.5 dùng tiêu chí Gain Ratio và tỉa cành bi quan (pessimistic error pruning), trong khi `scikit-learn` dùng Entropy/Gini và cost-complexity pruning (`ccp_alpha`). Thử nghiệm hiệu chỉnh cho thấy `ccp_alpha = 0.003` tỉa quá mạnh trên bài toán 26 lớp (`letter-recognit` tăng lỗi cơ sở từ `14.5%` lên `26.3%`).
   - *Giải pháp của nhóm:* Chọn `ccp_alpha = 0.0005` để lỗi cây đơn khớp sát C4.5 trên cả tập nhỏ lẫn tập lớn 26 lớp (`14.48%` so với `13.8%` của C4.5 trên `letter-recognit`).
   - *Lưu ý về phương pháp:* Giá trị `ccp_alpha = 0.0005` **được chọn dựa trên lỗi kiểm thử (test error)**, bằng cách so sánh với kết quả C4.5 của bài báo. Vì vậy, mức độ khớp giữa cây đơn của nhóm và C4.5 không phải là bằng chứng độc lập cho việc tái lập thành công. Kết quả boosting và bagging dùng cây quyết định có cùng giá trị này nên cũng có thể bị ảnh hưởng gián tiếp.
5. **Tiền xử lý không rò rỉ dữ liệu (Train-only preprocessing):**
   - Toàn bộ 9 ngưỡng thập phân vị của `Find-Decile`, từ điển giá trị phân loại, trung vị điền thiếu và mã hóa one-hot (+ cột chỉ báo thiếu) cho `DecisionTree` đều được khớp (`fit`) nghiêm ngặt trên `X_train` của từng fold/trial trước khi áp dụng cho `X_test`.
6. **Bootstrap phân bố nhãn sai nhanh cho Pseudo-loss Bagging:**
   - Với `letter-recognit` ($m = 16.000, k = 26 \implies |B| = 400.000$), việc rút $|B|$ cặp có hoàn lại bằng `rng.integers(0, |B|, size=|B|)` kết hợp `np.bincount` tương đương toán học tuyệt đối với phân bố đa thức đều `multinomial(|B|, 1/|B|)` nhưng nhanh hơn ~30 lần.

---

### 3. Phân tích tác động khi chỉnh sửa / loại bỏ thành phần (Ablation & Modification Analysis)

Nhóm tiến hành 4 thí nghiệm loại bỏ/chỉnh sửa có kiểm soát trên 6 bộ dữ liệu đại diện (`breast-cancer-w`, `cleve`, `iris`, `glass`, `pima-indians-di`, `splice`; 30 lượt stratified CV mỗi bộ, $T = 100$; kết quả lưu tại `report/ablation_summary.json`).

| Bộ dữ liệu | Cấu hình gốc (Reweight + $\log\frac{1}{\beta_t}$ + q=10) | (1) Đổi sang Resampling | (2) Bỏ trọng số phiếu (Uniform 1.0) | (3a) Giảm còn 5 phân vị (q=5) | (3b) Mở rộng vét cạn (Exhaustive) | (4) DT `ccp_alpha` = 0 / 0.0005 / 0.015 |
|---|---:|---:|---:|---:|---:|---:|
| `breast-cancer-w` ($k=2$) | **4.82** | 4.63 | 9.44 *(+4.62)* | 4.67 | 4.72 | 3.67 / 3.67 / **3.48** |
| `cleve` ($k=2$) | 18.58 | **18.04** | 25.60 *(+7.02)* | 17.70 | 18.37 | 20.16 / 20.16 / 20.26 |
| `iris` ($k=3$) | 4.67 | **4.44** | 4.67 *(+0.00)* | 5.33 | 6.22 | 5.33 / 5.33 / 5.33 |
| `glass` ($k=6$) | 28.98 | 30.39 | 30.38 *(+1.40)* | 33.33 *(+4.35)* | **28.83** | 20.77 / 20.77 / 21.08 |
| `pima-indians-di` ($k=2$) | 25.34 | **24.04** | 31.11 *(+5.77)* | 24.56 | 24.21 | 25.99 / 25.99 / 26.21 |
| `splice` ($k=3$, phân loại) | 4.69 | **4.54** | 6.37 *(+1.68)* | 4.69 | 4.69 | 4.62 / 4.69 / **4.16** |

![Phân tích Ablation](figures/fig5_ablation_study.png)

**Nhận định kỹ thuật từ kết quả Ablation:**
- **Tác động mạnh nhất — Trọng số bỏ phiếu $\log(1/\beta_t)$:** Loại bỏ trọng số phiếu làm lỗi tăng vọt trên hầu hết các bộ dữ liệu (`+4.62` điểm % trên `breast-cancer-w`, `+7.02` điểm % trên `cleve`, `+5.77` điểm % trên `pima-indians-di`). Lý do: ở các vòng sau, phân bố $D_t$ tập trung vào các mẫu khó/nhiễu nên bộ học yếu có $\epsilon_t$ gần $0.5$; nếu cho phiếu bằng nhau, các bộ học yếu kém này lấn át các bộ học chính xác ở vòng đầu.
- **Độ mịn ngưỡng chia (`q=5` vs `Find-Decile q=10` vs `Exhaustive`):** Trên bộ dữ liệu nhiều lớp liên tục như `glass`, tăng từ 5 phân vị lên 10 phân vị giảm lỗi tới **4.35 điểm %** (`33.33% → 28.98%`), trong khi mở rộng lên vét cạn (`FindAttrTest`) chỉ cải thiện thêm **0.15 điểm %** (`28.83%`). Đáng chú ý, trên tập nhỏ `iris` ($n=150$), `Find-Decile` (`4.67%`) còn tốt hơn vét cạn (`6.22%`) do lượng tử hóa ngưỡng đóng vai trò điều chuẩn nhẹ chống quá khớp. Trên `splice` (100% đặc trưng phân loại), cả 3 biến thể cho kết quả giống hệt nhau (`4.69%`), xác nhận cài đặt nhất quán.
- **Reweighting vs. Resampling:** Hai cơ chế tương đương nhau về xu hướng; `Resampling` tạo thêm nhiễu ngẫu nhiên nhẹ giúp giảm phương sai trên các tập nhị phân nhiều nhiễu (`pima-indians-di`, `cleve`), trong khi `Reweighting` ổn định hơn trên tập đa lớp nhỏ (`glass`: `28.98%` vs `30.39%`) và hoàn toàn tất định.
- **Mức độ tỉa cành trên `DecisionTree`:** Trên 6 bộ cỡ nhỏ–trung bình, `ccp_alpha=0` và `0.0005` gần như trùng khớp; tỉa mạnh hơn (`0.015`) có lợi trên `splice` (`4.69% → 4.16%`) và `breast-cancer-w` (`3.67% → 3.48%`), nhưng sẽ gây suy giảm nghiêm trọng trên tập nhiều lớp cỡ lớn như `letter-recognit` nếu đặt quá cao.

---

## 1.2.3. So sánh và phân tích kết quả

### 1. Bảng so sánh trực diện với kết quả bài báo gốc (Bảng 2, Freund & Schapire, 1996)

Tất cả các giá trị trong bảng là **tỷ lệ lỗi kiểm thử trung bình (%)** tại $T = 100$ vòng lặp theo đúng giao thức đánh giá của bài báo (10 lần × 10-fold CV cho 10 bộ không có tập test cố định; 20 lượt chạy trên tập test cố định cho `satimage` và `letter-recognit`). Ký hiệu **$\Delta_{\text{rel}}$** là độ lệch tương đối $(\text{Tái lập} - \text{Bài báo}) / \text{Bài báo} \times 100\%$.

#### Bảng 1a: Nhóm bộ học yếu đơn thuộc tính (`Find-Decile` tái lập vs. `FindAttrTest` bài báo)

| Bộ dữ liệu ($k$) | Base `–` (Ours / Paper) | M1 `boost` (Ours / Paper) | M1 `bag` (Ours / Paper) | M2 `boost` (Ours / Paper) | M2 `bag` (Ours / Paper) | $\Delta_{\text{rel}}$ AdaBoost tốt nhất (%) |
|---|---:|---:|---:|---:|---:|---:|
| `iris` (3) | 33.33 / 35.2 | 5.13 / 4.7 | 10.47 / 28.4 | **4.93** / **4.8** | 7.20 / 7.1 | +2.71% |
| `hepatitis` (2) | 18.30 / 19.7 | **19.10** / **18.6** | 18.00 / 16.8 | — | — | +2.69% |
| `glass` (6) | 50.58 / 51.5 | 50.58 / 51.1 | 50.40 / 50.9 | **28.55** / **29.4** | 47.13 / 54.2 | −2.89% |
| `audiology.stand` (24) | 53.50 / 53.5 | 53.50 / 53.5 | 53.50 / 53.5 | **22.52** / **23.6** | 61.38 / 65.7 | −4.58% |
| `cleve` (2) | 28.36 / 27.8 | **18.91** / **18.8** | 22.83 / 22.4 | — | — | +0.59% |
| `breast-cancer-w` (2) | 8.60 / 8.4 | **4.59** / **4.4** | 7.19 / 6.7 | — | — | +4.32% |
| `pima-indians-di` (2) | 26.09 / 26.1 | **24.82** / **24.4** | 26.23 / 26.1 | — | — | +1.72% |
| `hypothyroid` (2) | 4.89 / 2.2 | **1.51** / **1.0** | 3.21 / 2.2 | — | — | +51.00% *(+0.51 pp)* |
| `sick-euthyroid` (2) | 7.46 / 5.6 | **4.71** / **3.0** | 7.46 / 5.6 | — | — | +57.00% *(+1.71 pp)* |
| `splice` (3) | 36.68 / 37.0 | 9.16 / 9.2 | 36.29 / 35.6 | **4.59** / **4.4** | 34.67 / 33.4 | +4.32% |
| `satimage` (6) | 58.25 / 58.3 | 58.25 / 58.3 | 58.25 / 58.3 | **15.55** / **14.9** | 53.73 / 41.6 | +4.36% |
| `letter-recognit` (26) | 92.83 / 92.9 | 92.83 / 92.9 | 89.44 / 91.9 | **34.95** / **34.1** | 94.55 / 93.7 | +2.49% |
| *`waveform` (3, mở rộng)* | *43.05 / —* | *19.21 / —* | *42.96 / —* | ***15.39** / —* | *38.00 / —* | *—* |

*Sai lệch tuyệt đối trung bình (MAE) của AdaBoost (`Find-Decile` vs `FindAttrTest`) trên cả 12 bộ tái lập chỉ là **0.60 điểm phần trăm**.*

#### Bảng 1b: Nhóm cây quyết định (`DecisionTree sklearn` tái lập vs. `C4.5` bài báo)

*Lưu ý: `ccp_alpha` được chọn dựa trên lỗi kiểm thử (xem Mục 1.2.2, phần 2, điểm 4), cần tính đến điều này khi đọc mức độ khớp trong bảng.*

| Bộ dữ liệu ($k$) | Base `–` (Ours / Paper) | `boost` (Ours / Paper) | `bag` (Ours / Paper) | $\Delta_{\text{rel}}$ `boost` (%) | $\Delta_{\text{rel}}$ `bag` (%) |
|---|---:|---:|---:|---:|---:|
| `iris` (3) | 5.27 / 5.9 | **4.80** / **5.0** | 4.67 / 5.0 | −4.00% | −6.60% |
| `hepatitis` (2) | 24.32 / 21.2 | **14.90** / **16.3** | 16.83 / 17.5 | −8.59% | −3.83% |
| `glass` (6) | 31.08 / 31.7 | **20.76** / **22.7** | 22.90 / 25.7 | −8.55% | −10.89% |
| `audiology.stand` (24) | 19.96 / 23.1 | **17.07** / **16.2** | 16.98 / 20.1 | +5.37% | −15.52% |
| `cleve` (2) | 25.41 / 26.6 | **20.14** / **21.7** | 18.81 / 20.9 | −7.19% | −10.00% |
| `breast-cancer-w` (2) | 5.94 / 5.0 | **3.49** / **3.3** | 3.88 / 3.2 | +5.76% | +21.25% |
| `pima-indians-di` (2) | 28.85 / 28.4 | **25.68** / **25.7** | 23.84 / 24.4 | −0.08% | −2.30% |
| `hypothyroid` (2) | 1.27 / 0.8 | **1.01** / **1.0** | 0.84 / 0.8 | +1.00% | +5.00% |
| `sick-euthyroid` (2) | 2.92 / 2.2 | **2.11** / **2.1** | 2.05 / 2.1 | +0.48% | −2.38% |
| `splice` (3) | 7.03 / 5.8 | **4.69** / **4.9** | 4.44 / 5.2 | −4.29% | −14.62% |
| `satimage` (6) | 15.53 / 14.8 | **8.55** / **8.9** | 9.89 / 10.6 | −3.93% | −6.70% |
| `letter-recognit` (26) | 14.48 / 13.8 | **3.35** / **3.3** | 8.25 / 6.8 | +1.52% | +21.32% |
| *`waveform` (3, mở rộng)* | *23.87 / —* | ***15.15** / —* | *16.17 / —* | *—* | *—* |

*Sai lệch tuyệt đối trung bình (MAE) của AdaBoost (`DecisionTree` vs `C4.5`) trên cả 12 bộ tái lập chỉ là **0.57 điểm phần trăm**.*

---

### 2. Đối chiếu mức độ cải thiện của AdaBoost so với mô hình cơ sở và Bagging

Theo cách tính trong Mục 3.4 bài báo gốc, mức độ cải thiện tương đối được định nghĩa là $\text{Imp} = (\text{err}_{\text{base}} - \text{err}_{\text{ensemble}}) / \text{err}_{\text{base}} \times 100\%$, và tỷ lệ thắng–hòa–thua (Win–Tie–Loss) dùng ngưỡng chênh lệch $\ge 2$ điểm phần trăm:

| Chỉ số tổng hợp trên 12 bộ dữ liệu tái lập | Kết quả tái lập của nhóm | Kết quả bài báo gốc (tính trên cùng 12 bộ) | Mức độ tương đồng |
|---|---:|---:|---|
| Cải thiện TB của **AdaBoost + Find-Decile / FindAttrTest** so với Base | **49.69%** | **50.34%** | Gần như trùng khớp (chênh 0.65 pp) |
| Cải thiện TB của **Bagging (error) + Find-Decile / FindAttrTest** so với Base | **12.09%** | **6.64%** | Cùng xu hướng cải thiện rất thấp so với Boosting |
| Cải thiện TB của **AdaBoost + DecisionTree / C4.5** so với Base | **30.97%** | **22.46%** | Cao hơn nhẹ do cây `sklearn` đơn lẻ có lỗi nền cao hơn C4.5 trên một số tập |
| Cải thiện TB của **Bagging + DecisionTree / C4.5** so với Base | **28.44%** | **19.18%** | Cùng xu hướng kém nhẹ hơn Boosting |
| Tỷ lệ **Thắng–Hòa–Thua** (`±2%`): **Boosting vs. Bagging (Find-Decile)** | **9 – 3 – 0** | **9 – 3 – 0** | **Trùng khớp tuyệt đối** |
| Tỷ lệ **Thắng–Hòa–Thua** (`±2%`): **Boosting vs. Bagging (Tree)** | **2 – 10 – 0** | **3 – 9 – 0** | Không thua Bagging trên bất kỳ bộ nào |
| Tỷ lệ **Thắng–Hòa–Thua** (`±2%`): **Boosting (Find-Decile) vs. Single Tree** | **5 – 5 – 2** | **4 – 7 – 1** | Tái hiện đúng kết luận: Boosting stump đủ sức cạnh tranh C4.5 |

---

### 3. Trực quan hóa kết quả thực nghiệm

![So sánh Pseudo-loss và Ordinary error](figures/fig1_pseudoloss_vs_error.png)

![So sánh AdaBoost và Bagging](figures/fig2_boosting_vs_bagging.png)

![Đối chiếu kết quả tái lập và Bảng 2 bài báo](figures/fig3_replication_vs_paper.png)

![Độ nhạy theo số vòng lặp T](figures/fig4_rounds_sensitivity.png)

---

### 4. Lý giải nguyên nhân sai khác giữa kết quả tái lập và bài báo gốc

#### A. Lý giải chênh lệch số liệu trong Bảng 1a & Bảng 1b

1. **Giới hạn 9 ngưỡng thập phân vị (`Find-Decile`) trên dữ liệu mất cân bằng cực độ (`hypothyroid`, `sick-euthyroid`):**
   - Đây là hai bộ có độ lệch tương đối lớn nhất ở bảng `Find-Decile` (`hypothyroid`: `4.89% → 1.51%` so với `2.2% → 1.0%`; `sick-euthyroid`: `7.46% → 4.71%` so với `5.6% → 3.0%`).
   - *Nguyên nhân cốt lõi:* Cả hai tập tuyến giáp có tỷ lệ lớp bệnh rất nhỏ (~4.8% ở `hypothyroid` và ~9.3% ở `sick-euthyroid`), với ngưỡng chẩn đoán y sinh (như chỉ số TSH, FTI) nằm ở phần đuôi cực trị trên phân vị thứ 90–95%. Do `Find-Decile` chỉ đặt ngưỡng tối đa ở phân vị 90%, thuật toán không thể cắt trực tiếp vào vùng đuôi 95% trong một bước như `FindAttrTest` vét cạn, làm lỗi nền cao hơn; dù vậy AdaBoost.M1 vẫn kết hợp nhiều ngưỡng để kéo lỗi `hypothyroid` xuống `1.51%` (chỉ lệch `0.51 pp`).
2. **Thay thế Quinlan's C4.5 bằng `scikit-learn DecisionTreeClassifier`:**
   - Cây CART trong `scikit-learn` chỉ hỗ trợ chia nhị phân trên biến phân loại đã mã hóa one-hot (khác với chia đa nhánh của C4.5 trên `audiology.stand`, `splice`, `hepatitis`), không có cơ chế phân bổ trọng số xác suất cho giá trị thiếu như C4.5 (thay vào đó dùng điền trung vị + cờ báo thiếu), và dùng `ccp_alpha` thay cho tỉa cành bi quan. Điều này làm lỗi cây đơn (`dt_base`) hơi cao hơn C4.5 trên các tập nhiều giá trị thiếu hoặc nhiều biến phân loại (`hepatitis`: `24.32%` vs `21.2%`; `splice`: `7.03%` vs `5.8%`), nhưng sau khi áp dụng AdaBoost.M1, sai lệch giảm xuống dưới `2 pp` trên mọi tập, lớn nhất là `1.94 pp` trên `glass` (và trùng khớp tới `0.01–0.05 pp` trên `hypothyroid`, `sick-euthyroid`, `pima-indians-di`, `letter-recognit`).
3. **Khác biệt trên `iris` Bagging (`10.47%` vs `28.4%`) và `satimage` Pseudo-loss Bagging (`53.73%` vs `41.6%`):**
   - Với các bộ học yếu rất đơn giản (`Find-Decile`), chỉ một thay đổi nhỏ về thứ tự phá vỡ đồng hạng (tie-breaking) hoặc bước lượng tử hóa phân vị cũng khiến các cây stump bootstrap chọn thuộc tính hơi khác nhau giữa các fold. Trên `iris`, việc lượng tử hóa thập phân vị giúp các mẫu bootstrap luân phiên cắt trên cả `petal-length` và `petal-width`, vô tình tăng tính đa dạng cho Bagging.
4. **Cơ chế phân tầng (Stratified CV) và hạt giống ngẫu nhiên cố định:**
   - Bài báo gốc không công bố danh sách seed hay việc có phân tầng khi chia 10-fold CV hay không. Nhóm dùng stratified 10-fold CV lặp 10 lần với seed cố định `24127231..24127240`, giúp giảm phương sai ước lượng nhưng tạo ra sai lệch nhỏ ngẫu nhiên cỡ $\pm 0.2\text{–}1.5$ điểm % trên các tập cỡ nhỏ (`hepatitis` 155 mẫu, `glass` 214 mẫu, `audiology` 226 mẫu).

#### B. Lý giải điểm tương đồng và khác biệt trên các biểu đồ

- **Hình 1 (đối chiếu Hình 3 bài báo):** Tái hiện hoàn hảo kết luận trung tâm của Freund & Schapire: trên tất cả các bộ dữ liệu đa lớp ($k > 2$), các điểm Boosting đều nằm hẳn phía trên đường chéo $y = x$ — nghĩa là **AdaBoost.M2 (pseudo-loss) vượt trội tuyệt đối so với AdaBoost.M1 (ordinary error)**, đặc biệt khi $k \ge 6$ (`glass`: `28.55%` vs `50.58%`; `audiology`: `22.52%` vs `53.50%`; `satimage`: `15.55%` vs `58.25%`; `letter-recognit`: `34.95%` vs `92.83%`), nơi `AdaBoost.M1` bị dừng ngay ở vòng $t = 1$ do vi phạm điều kiện $\epsilon_t < 1/2$. Ngược lại, với Bagging, pseudo-loss cho kết quả phân hóa mạnh (tốt hơn trên `iris`, `glass`, nhưng tệ hơn hẳn trên `audiology` và `letter-recognit`), khớp sát Hình 3 của bài báo.
- **Hình 2 (đối chiếu Hình 4 bài báo):** Với `Find-Decile`, toàn bộ các điểm đều nằm trên hoặc sát đường chéo (AdaBoost thắng 9–3–0 so với Bagging), khẳng định Boosting giảm **độ chệch (bias)** hiệu quả vượt xa Bagging khi bộ học yếu quá đơn giản. Với `DecisionTree`, các điểm hội tụ sát đường chéo hơn, nhưng Boosting vẫn nổi trội trên các tập lớn nhiều lớp như `letter-recognit` (`3.35%` vs `8.25%`) và `satimage` (`8.55%` vs `9.89%`).
- **Hình 4 (Độ nhạy theo $T$ và cận trên lý thuyết):**
  - Tương tự nhận xét ở Mục 2.1 và Hình 7 của bài báo gốc, cận trên lý thuyết của Định lý 1/2 (đường chấm xám) lỏng hơn nhiều so với lỗi huấn luyện thực tế (đặc biệt ở bài toán đa lớp có hệ số nhân $k-1$ như `glass` và `letter-recognit`, nơi cận bị bão hòa ở 100%), nhưng phản ánh đúng xu hướng giảm đơn điệu theo $T$.
  - Trên các tập sạch/ít nhiễu (`breast-cancer-w`, `splice`, `letter-recognit`, `waveform`), lỗi kiểm thử tiếp tục giảm hoặc giữ ổn định ngay cả khi $T$ tăng lên 100 vòng mà **không có dấu hiệu quá khớp**. Riêng trên tập nhiều nhiễu y khoa cỡ nhỏ như `cleve`, lỗi test của `AdaBoost.M1 (Find-Decile)` đạt đáy quanh $T = 20\text{–}30$ (`17.56%`) rồi nhích nhẹ lên `18.91%` ở $T = 100$ — minh chứng thực nghiệm rõ nét cho hạn chế nhạy cảm với nhiễu của AdaBoost (tiền đề cho BrownBoost).
  - Trên tập mở rộng **`waveform`** ($n = 5.000, k = 3$), `AdaBoost.M2 (Find-Decile)` giảm lỗi mạnh từ `43.05%` xuống `15.39%` (xấp xỉ `AdaBoost.M1 + DecisionTree` là `15.15%` và vượt `Bagging + DecisionTree` là `16.17%`), một lần nữa khẳng định sức mạnh của pseudo-loss trên dữ liệu đa lớp liên tục ngoài Bảng 2.

