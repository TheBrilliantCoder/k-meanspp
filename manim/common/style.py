"""Color meanings, typography and layout shared by the video scenes."""

BACKGROUND = "#111827"
FOREGROUND = "#F3F4F6"
MUTED = "#B9C4D3"
POSITIVE = "#56B4E9"
NEGATIVE = "#E69F00"
HIGHLIGHT = "#F8E16C"
STUMP = "#D8B4FE"

# Pango resolves the generic family on each operating system.
FONT = "sans-serif"
TITLE_SIZE = 44
BODY_SIZE = 28
LABEL_SIZE = 22
SOURCE_SIZE = 17
SUBTITLE_HEIGHT = 0.95
FRAME_MARGIN = 0.45


def apply_theme() -> None:
    """Give every scene the same background, font and text colour.

    Call once at import time, before any Scene is created. Values passed
    explicitly to Text(...) or MathTex(...) still win over these defaults.
    """
    from manim import MarkupText, MathTex, Paragraph, Tex, Text, config

    config.background_color = BACKGROUND
    for cls in (Text, MarkupText, Paragraph):
        cls.set_default(font=FONT, color=FOREGROUND)
    for cls in (MathTex, Tex):
        cls.set_default(color=FOREGROUND)
