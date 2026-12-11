# Video trực quan hóa AdaBoost (Manim)

Video tiếng Anh, 1920×1080 (16:9), đăng trên YouTube. Kế hoạch và tiến độ: [checklist, Phần 1.3](../docs/checklist.md#phần-13-video-trực-quan-hóa-manim).

## Cấu trúc

| Đường dẫn | Nội dung |
|---|---|
| `scenes/` | Mỗi scene một tệp Python |
| `common/` | Bảng màu, kiểu chữ, thành phần đồ họa và dữ liệu minh họa AdaBoost.M1 |
| `assets/` | Tài nguyên tự dựng (icon, âm thanh, nhạc nền) |
| `media/` | Video do Manim sinh ra, không commit |
| `manim.cfg` | Cấu hình render: 1920×1080, 60 fps |
| `requirements.txt` | Phiên bản Manim |

## Cài đặt

**1. Thư viện Python** (dùng chung môi trường ảo `.venv` ở thư mục gốc repo):

```bash
python3 -m venv .venv
.venv/bin/pip install -r manim/requirements.txt
```

Trên Windows thay `.venv/bin/` bằng `.venv\Scripts\`.

**2. LaTeX** (bắt buộc cho công thức `MathTex`):

| Hệ điều hành | Cách cài |
|---|---|
| Debian / Ubuntu | `sudo apt install texlive texlive-latex-extra dvisvgm` |
| Windows | Cài [MiKTeX](https://miktex.org/download), cho phép tự tải gói khi thiếu |
| macOS | Cài [MacTeX](https://www.tug.org/mactex/) |

Không cần cài FFmpeg riêng: Manim 0.22 dùng thư viện PyAV có sẵn bộ mã hóa video.

## Render

Chạy từ thư mục `manim/` để Manim đọc `manim.cfg`:

```bash
cd manim
../.venv/bin/python -m manim render -ql scenes/setup_check.py TextCheck FormulaCheck SharedComponentsCheck
../.venv/bin/python -m manim render scenes/setup_check.py SharedComponentsCheck
```

- `-ql`: bản nháp nhanh 854×480, 15 fps.
- Không có cờ chất lượng: bản cuối 1920×1080, 60 fps theo `manim.cfg`.
- Video nằm trong `media/videos/<tên tệp>/<chất lượng>/`.

## Kiểm tra môi trường

Trên Windows, chạy `../.venv/Scripts/python.exe -m manim` với cùng các tham số. Chạy dưới dạng `python -m manim` từ thư mục `manim/` để Python tìm thấy mô-đun `common`.

[`scenes/setup_check.py`](scenes/setup_check.py) có ba scene kiểm tra.

- `TextCheck`: chữ và hình, không cần LaTeX.
- `FormulaCheck`: công thức AdaBoost.M1. Kiểm tra cả `latex` và `dvisvgm` có trong `PATH` sau khi cài LaTeX ở bước 2.
- `SharedComponentsCheck`: điểm trước và sau khi đổi trọng số, ngưỡng chia, thanh phiếu, nhãn nguồn và vùng phụ đề. Khung nét mờ ở đáy chỉ dùng để kiểm tra bố cục.

Đã kiểm tra `TextCheck` trên Debian 13, Python 3.13.5, Manim 0.22.1: ra video 1920×1080, 60 fps.

Trên Windows 11, môi trường ảo mới với Python 3.14.6 và Manim 0.22.1 đã render `TextCheck` và `FormulaCheck` ở 480p/15 fps, cùng `SharedComponentsCheck` ở 480p/15 fps lẫn 1080p/60 fps. Bản kiểm tra công thức dùng TeX Live 2026 (TinyTeX) với `dvisvgm` 3.6.

## Thành phần dùng chung

- [`common/style.py`](common/style.py) định nghĩa nền, cỡ chữ, màu và vùng phụ đề. Dùng tròn xanh dương cho lớp dương, vuông cam cho lớp âm, vàng nhạt để tô điểm đang giải thích và tím cho đường chia của stump. Hàm `apply_theme()` đặt nền, font và màu chữ mặc định cho mọi scene; `s01_problem.py` đã gọi sẵn nên các scene import từ đó tự nhận theme, scene mới không import `s01_problem` thì gọi `apply_theme()` ngay sau phần import.
- [`common/visuals.py`](common/visuals.py) cung cấp `weighted_points`, `stump_line`, `vote_bar`, `source_label` và `subtitle_safe_area`. Màu và hình của điểm mã hóa nhãn thật, diện tích mã hóa trọng số.
- [`common/m1_demo.py`](common/m1_demo.py) tạo 12 điểm bằng seed 24127231, huấn luyện ba stump theo sai số có trọng số và tính điểm bỏ phiếu. Ví dụ hoạt động với các thư viện cài từ `manim/requirements.txt`.
