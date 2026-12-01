"""Small Manim objects that scenes can compose and animate."""

from collections.abc import Sequence
from math import pi, sqrt

from manim import DOWN, LEFT, RIGHT, Axes, Circle, DashedLine, Line, Rectangle, Square, Text, VGroup, config

from .m1_demo import DecisionStump
from .style import (
    BODY_SIZE,
    FONT,
    FOREGROUND,
    FRAME_MARGIN,
    MUTED,
    NEGATIVE,
    POSITIVE,
    SOURCE_SIZE,
    STUMP,
    SUBTITLE_HEIGHT,
)


def weighted_points(
    axes: Axes,
    points: Sequence[Sequence[float]],
    labels: Sequence[int],
    weights: Sequence[float],
) -> VGroup:
    """Use shape as well as color for class and marker area for relative weight."""
    uniform_weight = 1 / len(weights)
    markers = VGroup()
    for (x, y), label, weight in zip(points, labels, weights, strict=True):
        radius = 0.10 * sqrt(weight / uniform_weight)
        if label == 1:
            marker = Circle(radius=radius, color=POSITIVE, fill_opacity=1, stroke_width=0)
        else:
            marker = Square(
                side_length=sqrt(pi) * radius,
                color=NEGATIVE,
                fill_opacity=1,
                stroke_width=0,
            )
        markers.add(marker.move_to(axes.c2p(x, y)).set_z_index(3))
    return markers


def stump_line(axes: Axes, stump: DecisionStump) -> DashedLine:
    """Draw the threshold across the visible data axes."""
    if stump.axis == 0:
        start = axes.c2p(stump.threshold, axes.y_range[0])
        end = axes.c2p(stump.threshold, axes.y_range[1])
    else:
        start = axes.c2p(axes.x_range[0], stump.threshold)
        end = axes.c2p(axes.x_range[1], stump.threshold)
    return DashedLine(start, end, color=STUMP, stroke_width=3).set_z_index(2)


def vote_bar(label: str, weight: float, color: str = FOREGROUND, *, unit_width: float = 1.0) -> VGroup:
    """Draw a labeled bar with a length proportional to its vote weight."""
    name = Text(label, font=FONT, font_size=BODY_SIZE, color=FOREGROUND)
    bar = Line(stroke_width=12, color=color).put_start_and_end_on(LEFT, RIGHT)
    bar.scale_to_fit_width(weight * unit_width)
    bar.next_to(name, RIGHT, buff=0.24)
    return VGroup(name, bar)


def source_label(text: str) -> Text:
    """Place an on-screen citation just above the subtitle area."""
    return Text(text, font=FONT, font_size=SOURCE_SIZE, color=MUTED).to_edge(
        DOWN, buff=SUBTITLE_HEIGHT + 0.12
    ).to_edge(LEFT, buff=FRAME_MARGIN)


def subtitle_safe_area() -> Rectangle:
    """Return a guide for layout checks, measured from the bottom of the frame."""
    return Rectangle(
        width=config.frame_width - 2 * FRAME_MARGIN,
        height=SUBTITLE_HEIGHT,
        stroke_color=MUTED,
        stroke_opacity=0.4,
    ).to_edge(DOWN, buff=0)
