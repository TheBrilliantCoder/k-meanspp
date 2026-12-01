# Chuẩn bị dữ liệu và cấu hình thực nghiệm AdaBoost

Mục 1.2.1 B và C dùng 12 bộ từ Bảng 1 của Freund và Schapire (1996). Nhóm giữ thêm Waveform phiên bản 1 để làm thực nghiệm mở rộng.

## Chạy từ thư mục gốc của repo

Yêu cầu Python 3.10 trở lên. Pipeline dùng thư viện chuẩn, nên không cần cài gói Python từ bên ngoài. Máy cần kết nối Internet ở lần tải đầu.

```powershell
python -m src.experiments.prepare_data iris letter-recognit
python -m src.experiments.prepare_data
```

Lệnh đầu chuẩn bị hai bộ để chạy thử. Lệnh sau chuẩn bị đủ 13 bộ. Mặc định, tệp nguồn được lưu trong `src/data/cache/` và mỗi bộ có một tệp JSON trong `src/experiments/output/`. Có thể đổi hai thư mục bằng `--cache` và `--output`. Cả hai thư mục mặc định được bỏ qua khi commit.

## Dữ liệu dùng cho báo cáo

| Tên bộ | Phạm vi | Mẫu × đặc trưng | Lớp quan sát được | Ô thiếu | Nguồn và cách đọc |
|---|---|---|---|---|---|
| `breast-cancer-w` | Nhóm nêu | 699 × 9 | 2 | 16 | `breast-cancer-wisconsin.data`. Bỏ ID, nhãn ở cuối và giữ ô thiếu ở Bare Nuclei. [UCI](https://archive.ics.uci.edu/dataset/15/breast) |
| `iris` | Nhóm nêu | 150 × 4 | 3 | 0 | `iris.data`. Dùng tệp có tên gốc, bỏ dòng trống và đọc nhãn ở cuối. [UCI](https://archive.ics.uci.edu/dataset/53/iris) |
| `cleve` | Nhóm nêu | 303 × 13 | 2 | 6 | `processed.cleveland.data`. Ánh xạ nhãn 0 về 0 và nhãn 1–4 về 1. Giữ 7 cột phân loại và 6 cột số. [UCI](https://archive.ics.uci.edu/dataset/45/heart+disease) |
| `glass` | Nhóm nêu | 214 × 9 | 6 | 0 | `glass.data`. Bỏ ID và giữ nhãn cuối. Tệp có nhãn 1, 2, 3, 5, 6, 7. Bảng 1 ghi 7 lớp. [UCI](https://archive.ics.uci.edu/dataset/42/glass+identification) |
| `splice` | Nhóm nêu | 3.190 × 60 | 3 | 0 | `splice.data`. Nhãn ở đầu và bỏ tên mẫu. Tách mỗi chuỗi thành 60 vị trí phân loại, giữ nguyên ký hiệu nguồn. [UCI](https://archive.ics.uci.edu/dataset/69/molecular-biology-splice-junction-gene-sequences) |
| `letter-recognit` | Nhóm nêu | 20.000 × 16 | 26 | 0 | `letter-recognition.data`. Nhãn ở đầu. Giữ thứ tự để lấy 16.000 mẫu đầu làm train. [UCI](https://archive.ics.uci.edu/dataset/59/letter+recognition) |
| `hepatitis` | Chọn thêm | 155 × 19 | 2 | 167 | `hepatitis.data`. Nhãn ở đầu. Giữ 13 cột phân loại và 6 cột số. [UCI](https://archive.ics.uci.edu/dataset/46/hepatitis) |
| `pima-indians-di` | Chọn thêm | 768 × 8 | 2 | 0 | `dataset_37.arff`. Bản Pima trên OpenML, nhãn ở cuối. Giữ giá trị 0 theo nguồn. [OpenML](https://www.openml.org/d/37) |
| `hypothyroid` | Chọn thêm | 3.163 × 25 | 2 | 5.329 | `hypothyroid.data`. Nhãn ở đầu. Phân loại cột theo tệp `.names`. [UCI](https://archive.ics.uci.edu/dataset/102/thyroid+disease) |
| `sick-euthyroid` | Chọn thêm | 3.163 × 25 | 2 | 5.329 | `sick-euthyroid.data`. Nhãn ở đầu. Phân loại cột theo tệp `.names`. [UCI](https://archive.ics.uci.edu/dataset/102/thyroid+disease) |
| `audiology.stand` | Chọn thêm | 226 × 69 | 24 | 317 | Gộp `audiology.standardized.data` và `audiology.standardized.test`, bỏ ID và giữ nhãn cuối. UCI chia 200/26, còn Bảng 1 ghi 226 mẫu và không chỉ định test riêng. [UCI](https://archive.ics.uci.edu/dataset/8/audiology+standardized) |
| `satimage` | Chọn thêm | 6.435 × 36 | 6 | 0 | Dùng `sat.trn` và `sat.tst` theo thứ tự, giữ cách chia 4.435/2.000. Nhãn ở cuối. [UCI](https://archive.ics.uci.edu/dataset/146/statlog+landsat+satellite) |
| `waveform` | Nhóm nêu, mở rộng | 5.000 × 21 | 3 | 0 | `data.csv` phiên bản 1. Bỏ dòng tiêu đề, nhãn ở cuối. [UCI](https://archive.ics.uci.edu/dataset/107/waveform) |

Số ô thiếu đếm các giá trị `?` hoặc ô trống trong đặc trưng. UCI ghi nhận lo ngại về chất lượng hai tệp tuyến giáp. Nhóm dùng đúng hai tệp mang tên tương ứng với Bảng 1.

## Cách chia và đo kết quả

- Đặt **T = 100** cho lượt đối chiếu chính của AdaBoost và Bagging. Chỉ số đối chiếu là tỷ lệ dự đoán sai trung bình trên test, tính theo phần trăm. Huấn luyện từng mô hình cơ sở trên đúng tập train dùng cho ensemble để có kết quả đối chiếu.
- Với Letter Recognition và Satimage, giữ tập test cố định và cấp 20 seed từ `24127231` đến `24127250` cho 20 lượt chạy mỗi thuật toán.
- Với các bộ còn lại, dùng 10-fold cross-validation lặp 10 lần với seed `24127231` đến `24127240`. Cách cài đặt này phân tầng theo nhãn và lưu sẵn chỉ số của từng fold. Một số lớp hiếm của Audiology có dưới 10 mẫu, nên có thể vắng mặt trong một fold. Khi đánh giá, dùng danh sách lớp của cả bộ để diễn giải nhãn và cột điểm một cách nhất quán.
- Số lượt đánh giá theo Mục 3.3 của bài báo. Seed cụ thể và cách phân tầng là lựa chọn của nhóm vì bài báo chỉ nêu số lần lặp và số fold. [Bài báo, Mục 3.3](https://www.schapire.net/papers/FreundSc96.pdf#page=6)

## Dùng chung với mã thuật toán

`load_dataset(name)` trả về `X`, `y`, các vị trí cột phân loại và danh sách lớp. `X` giữ số thực cho cột số, chuỗi cho cột phân loại và `None` cho ô thiếu. `y` dùng chuỗi để giữ nhãn nhất quán. Chỉ số trong JSON bắt đầu từ 0 và trỏ vào đúng thứ tự dữ liệu mà hàm trả về.

```python
from src.data.datasets import load_dataset
from src.experiments.prepare_data import evaluation_splits

dataset = load_dataset("iris")
trial = next(evaluation_splits("iris", dataset.y))
X_train = [dataset.X[i] for i in trial["train"]]
y_train = [dataset.y[i] for i in trial["train"]]
X_test = [dataset.X[i] for i in trial["test"]]
y_test = [dataset.y[i] for i in trial["test"]]
```

Pipeline chuẩn hóa định dạng mà không ước lượng tham số từ dữ liệu. Khi nối mô hình, bộ học kiểu FindAttrTest có thể xử lý `None` bằng nhánh riêng. Nếu cần điền thiếu hoặc mã hóa cột phân loại cho cây scikit-learn, hãy khớp bộ biến đổi trên `X_train` của từng lượt rồi áp dụng cho `X_test`. Tương tự, tính ngưỡng phân vị của Find-Decile từ tập train. Hai thay đổi so với bài báo cần ghi trong phần kết quả là dùng ngưỡng phân vị giới hạn và dùng cây scikit-learn thay C4.5.

## Môi trường và kiểm tra

Đã kiểm tra pipeline trên Windows 11 x64 (build 26300), Python 3.14.6, Intel Core Ultra 7 155H (16 nhân, 22 luồng logic) và 31,37 GiB RAM theo hệ điều hành. Pipeline chỉ dùng thư viện chuẩn đi kèm Python 3.14.6, nên `requirements.txt` không có gói bên ngoài cần cài. Script sinh `environment.json` để ghi Python, hệ điều hành, kiến trúc, CPU và số luồng logic của máy chạy.

Đã tải và nạp đủ 13 bộ, sau đó chạy lại từ cache và đối chiếu SHA-256 của cả 13 tệp cấu hình. Đã kiểm tra 1.140 lượt chia, gồm đủ mẫu và không trùng train/test, với mỗi mẫu được dùng làm test đúng một lần trong mỗi lần lặp cross-validation. Từng JSON cũng lưu SHA-256 của tệp nguồn để đối chiếu giữa các máy.


## Chạy thực nghiệm mô hình, Ablation và xuất biểu đồ (Phần 1.2.2 & 1.2.3)

Cài đặt thư viện trong môi trường ảo (`.venv`):

```powershell
pip install -r src/requirements.txt
```

Chạy toàn bộ thực nghiệm tái lập (13 bộ dữ liệu, $T=100$), nghiên cứu Ablation và xuất 5 biểu đồ:

```powershell
python -m src.experiments.run_experiments --workers 8
python -m src.experiments.ablation_study --workers 4
python -m src.experiments.generate_figures
```

Tạo lại các bảng so sánh và số liệu tổng hợp của Mục 1.2.3 từ `report/results_summary.json` (in ra Markdown, không tự sửa báo cáo):

```powershell
python -m src.experiments.summarize_results
```

Kết quả JSON được lưu tại `report/results_summary.json`, `report/ablation_summary.json`, hình ảnh tại `report/figures/`, và báo cáo chi tiết tại `report/section_1_2_2_and_1_2_3.md`.
