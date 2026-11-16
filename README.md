# TÌM HIỂU THUẬT TOÁN K-MEANS++

Dự án này giúp cả nhóm nắm vững cách thức hoạt động cốt lõi của thuật toán `k-means++`, 
những bài toán mà thuật toán này giải quyết, các hạn chế còn tồn tại cũng như cách cài đặt chi tiết từ đầu.

## THÀNH VIÊN & PHÂN CÔNG

| Việc cần làm | Người thực hiện | Tiến độ | Deadline |
| :--- | :--- | :--- | :--- |
| Phần 1.1.2 (A, B, C) | 24127427 | TODO | 24/11/2026 |
| Phần 1.1.2 (D) và phần 1.1.3 | 24127441 | TODO | 24/11/2026 |
| Phần 1.2.1 (B, C) | 24127231 | TODO | 24/11/2026 |
| Phần 1.2.2 và phần 1.2.3 | 24127300 | TODO | 24/11/2026 |

*NOTE: Do nhóm trưởng chưa chắc chắn về độ khó của từng đầu việc nên các bạn sau khi 
nhận nhiệm vụ có thể phản hồi lại giúp mình để được hỗ trợ kịp thời hoặc ưu tiên phân 
công các phần việc nhẹ nhàng hơn ở giai đoạn sau.*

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

