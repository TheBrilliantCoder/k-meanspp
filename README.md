# TÌM HIỂU THUẬT TOÁN ADABOOST

Dự án này giúp cả nhóm nắm vững cách thức hoạt động cốt lõi của thuật toán `AdaBoost`, 
những bài toán mà thuật toán này giải quyết, các hạn chế còn tồn tại cũng như cách cài đặt chi tiết từ đầu.

## THÀNH VIÊN & PHÂN CÔNG

| Việc cần làm | Người thực hiện | Tiến độ | Deadline |
| :--- | :--- | :--- | :--- |
| Phần 1.1.2 (A, B, C) | 24127427 | DONE | 24/11/2026 |
| Phần 1.1.2 (D) và phần 1.1.3 | 24127441 | DONE | 24/11/2026 |
| Phần 1.2.1 (B, C) | 24127231 | DONE | 24/11/2026 |
| Phần 1.2.2 và phần 1.2.3 | 21127300 | DONE | 24/11/2026 |

*NOTE: Do nhóm trưởng chưa chắc chắn về độ khó của từng đầu việc nên các bạn sau khi 
nhận nhiệm vụ có thể phản hồi lại giúp mình để được hỗ trợ kịp thời hoặc ưu tiên phân 
công các phần việc nhẹ nhàng hơn ở giai đoạn sau.*

## PHÂN CÔNG VIDEO MANIM (PHẦN 1.3)

Video tiếng Anh, khoảng 8:50, đăng YouTube. Kế hoạch chi tiết các mục A–G: [checklist, Phần 1.3](docs/checklist.md#phần-13-video-trực-quan-hóa-manim). Mục A (thiết lập môi trường) đã xong.

| Việc cần làm | Người thực hiện | Tiến độ | Deadline |
| :--- | :--- | :--- | :--- |
| Trưởng kịch bản (Mục B): chốt thông điệp chính, ghép lời thoại cả nhóm. Scene 1 (bài toán), Scene 2 (Boost-by-Majority, Bagging), Scene 8 (tài liệu tham khảo) | 24127427 | TODO | 10/12/2026 |
| Scene 4 (cận lỗi lý thuyết), Scene 5 (AdaBoost.M2), Scene 7 (hạn chế và kết luận). Kiểm tra độ chính xác công thức toàn video | 24127441 | TODO | 10/12/2026 |
| Thành phần dùng chung (Mục C: bảng màu, font, khối hình, dữ liệu minh họa 2D). Scene 3 (AdaBoost.M1). Kiểm tra mã Manim chạy được từ môi trường sạch | 24127231 | TODO | 10/12/2026 |
| Scene 6 (kết quả thực nghiệm). AI Voice, phụ đề, nhạc nền, ghép video và đăng YouTube (Mục E, F, G) | 21127300 | TODO | 10/12/2026 |

**Thứ tự thực hiện:**
1. Mỗi người viết lời thoại cho scene của mình, 24127427 ghép lại; song song, 24127231 làm thành phần dùng chung. Cả nhóm duyệt kịch bản.
2. 21127300 thử AI Voice sớm trên một scene; nếu không ổn thì chuyển sang tự thu âm ngay.
3. Tạo giọng đọc cho từng scene trước, người phụ trách scene căn chuyển động theo âm thanh.
4. Dựng scene song song.
5. Duyệt chéo: 24127427 ↔ 24127441, 24127231 ↔ 21127300 (công thức, số liệu, trích dẫn, độ rõ chữ).
6. 21127300 ghép và đăng video sau khi cả nhóm xem bản cuối. Mọi người gửi danh sách công cụ AI đã dùng để đưa vào báo cáo.

**Quy ước mã nguồn:**
- Mỗi scene một file trong `manim/scenes/`, đặt tên theo số scene: `s01_problem.py`, `s03_adaboost_m1.py`, ...
- Mã dùng chung đặt trong `manim/common/`, do 24127231 phụ trách; cần sửa thì báo hoặc mở PR cho 24127231.
- Mỗi người làm trên nhánh riêng và gộp vào `main` qua pull request.

## CẤU TRÚC DỰ ÁN

```text
k-meanspp/
├── report/
│   ├── figures/                 # Hình ảnh sơ đồ, biểu đồ thực nghiệm, biểu đồ Manim đã xuất
│   ├── report.pdf               # Báo cáo chính thức của đồ án (PDF)
├── src/
│   ├── data/                    # Thứa chứa dữ liệu (hoặc script tự động tải dữ liệu UCI/Norm25)
│   ├── models/                  # Mã nguồn cài đặt thuật toán (kmeans_scratch.py, kmeans_plusplus.py)
│   ├── experiments/             # Các script chạy thực nghiệm (run_experiments.py, ablation_study.py)
│   ├── utils/                   # Các hàm hỗ trợ (metrics, plotting, logging wandb)
│   ├── requirements.txt         # Danh sách các thư viện Python (numpy, scikit-learn, matplotlib, wandb, ...)
│   └── README.md                # Hướng dẫn cách chạy mã nguồn thực nghiệm
├── manim/
│   ├── media/                   # Thư mục tự sinh của Manim (video render, hình ảnh tạm)
│   ├── scenes/                  # Các file code Python Manim (ví dụ: intro_scene.py, seeding_scene.py)
│   ├── assets/                  # Tài nguyên phụ trợ (icon, hình vẽ tự dựng, âm thanh, nhạc nền)
│   ├── manim.cfg                # Cấu hình chất lượng video Manim (1080p, 60fps, v.v.)
│   └── README.md                # Hướng dẫn cách render video Manim
├── .gitignore                   # Các file/thư mục ẩn không đưa lên git (ví dụ: __pycache__, media/, .env)
├── README.md                    # Giới thiệu tổng quan đồ án, thông tin thành viên và hướng dẫn chạy toàn bộ
└── LICENSE                      # Giấy phép mã nguồn mở (tùy chọn, ví dụ MIT)
```

