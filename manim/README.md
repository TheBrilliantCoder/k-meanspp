# Video trực quan hóa AdaBoost (Manim)

Video tiếng Anh, 1920×1080 (16:9), đăng trên YouTube. Kế hoạch và tiến độ: [checklist, Phần 1.3](../docs/checklist.md#phần-13-video-trực-quan-hóa-manim).

## Cấu trúc

| Đường dẫn | Nội dung |
|---|---|
| `scenes/` | Mỗi scene một tệp Python |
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
../.venv/bin/manim render -ql scenes/setup_check.py TextCheck
../.venv/bin/manim render scenes/setup_check.py TextCheck
```

- `-ql`: bản nháp nhanh 854×480, 15 fps.
- Không có cờ chất lượng: bản cuối 1920×1080, 60 fps theo `manim.cfg`.
- Video nằm trong `media/videos/<tên tệp>/<chất lượng>/`.

## Kiểm tra môi trường

[`scenes/setup_check.py`](scenes/setup_check.py) có hai scene:

- `TextCheck`: chữ và hình, không cần LaTeX.
- `FormulaCheck`: công thức AdaBoost.M1, cần LaTeX. Nếu báo lỗi không tìm thấy `latex`, hãy cài LaTeX ở bước 2.

Đã kiểm tra `TextCheck` trên Debian 13, Python 3.13.5, Manim 0.22.1: ra video 1920×1080, 60 fps.
