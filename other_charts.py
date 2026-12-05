import re
from itertools import combinations
from statistics import median

import cv2
import numpy as np

from grouped_chart import find_rectangles, read_text
from ring_comparison import nested_ring_rows


def color_distance(hue, color):
    distance = np.abs(hue.astype(np.int16) - color)
    return np.minimum(distance, 180 - distance)


def color_peaks(hues, minimum):
    counts = np.bincount(hues, minlength=180)
    peaks = []
    while counts.max() >= minimum:
        color = int(counts.argmax())
        peaks.append(color)
        counts[color_distance(np.arange(180), color) <= 14] = 0
    return peaks


def image_colors(image):
    hue, saturation, value = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    return hue, (saturation >= 75) & (value >= 60)


def swatch_labels(image, items, colors, in_legend, default):
    names = {}
    for swatch in find_rectangles(image, minimum_fraction=0.00025):
        if not in_legend(swatch):
            continue
        color = min(colors, key=lambda hue: color_distance(np.array(swatch.color), hue))
        if color_distance(np.array(swatch.color), color) > 8:
            continue
        matches = [item for item in items
                   if -2 <= item.left - swatch.right <= max(12, swatch.height * 2)
                   and abs(item.y - (swatch.y + swatch.height / 2)) <= max(5, swatch.height * 0.65)
                   and item.confidence >= 0.4 and any(char.isalpha() for char in item.content)]
        if matches:
            label = min(matches, key=lambda item: item.left).content
            if label not in names.values():
                names.setdefault(color, label)

    for index, color in enumerate(colors, 1):
        if color not in names:
            label = f"{default} {index}"
            while label in names.values():
                label += " (unnamed)"
            names[color] = label
    return names


def pie_rows(reader, image, doughnut=False):
    hue, colored = image_colors(image)
    if doughnut:
        nested = nested_ring_rows(reader, image, colored)
        if nested is not None:
            return nested
    size = max(3, int(min(image.shape[:2]) * 0.018) | 1)
    shape = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    joined = cv2.morphologyEx(colored.astype(np.uint8), cv2.MORPH_CLOSE, shape)
    contours, _ = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []

    contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    x, y, width, height = cv2.boundingRect(contour)
    if (min(width, height) < 32 or min(width, height) / max(width, height) < 0.85
            or not perimeter or 4 * np.pi * area / perimeter ** 2 < 0.76):
        return []

    # Sample rings away from the outside border and any hole in the middle.
    angles = np.linspace(0, 2 * np.pi, 1440, endpoint=False)
    radius = min(width, height) / 2
    if doughnut:
        inner = colored[round(y + height / 2 - radius * 0.18):round(y + height / 2 + radius * 0.18),
                        round(x + width / 2 - radius * 0.18):round(x + width / 2 + radius * 0.18)]
        if inner.size == 0 or inner.mean() > 0.2:
            return []
        rings = np.arange(0.34, 0.94, 0.04)
    else:
        rings = np.array([0.52, 0.66, 0.8])
    radii = rings[:, None] * radius
    xs = np.rint(x + width / 2 + radii * np.cos(angles)).astype(int)
    ys = np.rint(y + height / 2 + radii * np.sin(angles)).astype(int)
    valid = colored[ys, xs]
    if doughnut:
        complete_rings = valid.mean(axis=1) >= 0.84
        if complete_rings.sum() < 2:
            return []
        xs, ys, valid = xs[complete_rings], ys[complete_rings], valid[complete_rings]
    if valid.mean() < 0.85:
        return []

    samples = hue[ys, xs][valid]
    colors = color_peaks(samples, max(10, len(samples) * 0.018))
    if len(colors) < 2:
        return []
    distances = np.stack([color_distance(samples, color) for color in colors])
    nearest = distances.argmin(axis=0)
    counts = np.bincount(nearest[distances.min(axis=0) <= 12], minlength=len(colors))
    if counts.sum() < len(samples) * 0.92:
        return []

    def in_legend(swatch):
        return (swatch.right < x or swatch.x > x + width or swatch.bottom < y
                or swatch.y > y + height) and max(swatch.width, swatch.height) < min(width, height) * 0.2

    items = read_text(reader, image)
    names = swatch_labels(image, items, colors, in_legend, "Slice")
    return [{"Category": names[color], "Percent": round(100 * int(count) / int(counts.sum()), 1)}
            for color, count in zip(colors, counts)]


def numeric_tick(text):
    normalized = text.replace("−", "-").replace(",", "")
    match = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*([kKmMbB%]?)", normalized)
    if match is None:
        return None
    scale = {"k": 1_000, "m": 1_000_000, "b": 1_000_000_000}.get(match[2].lower(), 1)
    return float(match[1]) * scale


def fit_numeric_axis(items, horizontal):
    candidates = [(item, numeric_tick(item.content)) for item in items if item.confidence >= 0.4]
    ticks = [(item, value) for item, value in candidates if value is not None]
    if not ticks:
        return None
    tolerance = max(4, median(item.bottom - item.top for item, _ in ticks) * 0.45)

    def position(item):
        return item.x if horizontal else item.y

    def alignment(item):
        return item.y if horizontal else item.right

    best = []
    for (first, start), (last, end) in combinations(ticks, 2):
        distance = position(last) - position(first)
        if abs(alignment(first) - alignment(last)) > tolerance or abs(distance) < tolerance * 2:
            continue
        slope = (end - start) / distance
        if slope == 0 or (slope > 0) != horizontal:
            continue
        intercept = start - slope * position(first)
        aligned = [(item, value) for item, value in ticks
                   if abs(alignment(item) - alignment(first)) <= tolerance
                   and abs(value - (slope * position(item) + intercept)) <= abs(slope) * tolerance]
        if len(aligned) > len(best):
            best = aligned
    if len({value for _, value in best}) < 3:
        return None
    positions = [position(item) for item, _ in best]
    slope, intercept = np.polyfit(positions, [value for _, value in best], 1)
    return (float(slope), float(intercept), max(alignment(item) for item, _ in best),
            min(positions), max(positions), tolerance)


def fit_line_axis(items, image_width):
    return fit_numeric_axis([item for item in items if item.right <= image_width * 0.35],
                            horizontal=False)


def line_rows(reader, image):
    items = read_text(reader, image)
    axis = fit_line_axis(items, image.shape[1])
    if axis is None:
        return []
    slope, intercept, left, top, bottom, tolerance = axis
    plot_height = bottom - top
    # An axis break can leave extra space between the lowest calibrated tick
    # and the category labels. Use the image height when looking for that row.
    label_limit = bottom + max(plot_height * 0.24, image.shape[0] * 0.32)
    words = [item for item in items if item.x > left + tolerance * 2
             and bottom + tolerance < item.y <= label_limit
             and item.confidence >= 0.4 and any(char.isalnum() for char in item.content)]
    candidates = [[word for word in words if abs(word.y - item.y) <= tolerance] for item in words]
    label_row = max(candidates, key=lambda row: (len(row), -median(item.y for item in row)), default=[])
    labels = sorted(label_row, key=lambda item: item.x)
    if len(labels) < 2:
        return []

    hue, colored = image_colors(image)
    start = max(0, round(top - tolerance))
    stop = min(image.shape[0], round(bottom + tolerance))
    region = np.s_[start:stop, round(labels[0].x):round(labels[-1].x) + 1]
    colors = color_peaks(hue[region][colored[region]], max(18, (stop - start) * 0.12))
    if not colors:
        return []

    points = {}
    for color in colors:
        mask = colored[start:stop] & (color_distance(hue[start:stop], color) <= 8)
        values = []
        for label in labels:
            x = round(label.x)
            offsets = sorted(range(-round(tolerance), round(tolerance) + 1), key=abs)
            value = None
            for dx in offsets:
                if not 0 <= x + dx < image.shape[1]:
                    continue
                hits = np.flatnonzero(mask[:, x + dx])
                if len(hits) and hits[-1] - hits[0] <= plot_height * 0.13:
                    value = round(slope * (start + float(np.median(hits))) + intercept, 1)
                    break
            values.append(value)
        if sum(value is not None for value in values) >= max(2, len(labels) * 0.6):
            points[color] = values

    if not points:
        return []

    def in_legend(swatch):
        return (swatch.bottom < top or swatch.x > labels[-1].x + tolerance) and swatch.height <= tolerance * 3

    names = swatch_labels(image, items, list(points), in_legend, "Series")
    return [{"Category": label.content, **{names[color]: points[color][i] for color in points}}
            for i, label in enumerate(labels)]


def scatter_rows(reader, image):
    items = read_text(reader, image)
    y_axis = fit_line_axis(items, image.shape[1])
    if y_axis is None:
        return []
    y_slope, y_offset, axis_left, top, bottom, tolerance = y_axis
    x_axis = fit_numeric_axis([item for item in items if item.x > axis_left
                               and bottom < item.y <= bottom + (bottom - top) * 0.24],
                              horizontal=True)
    if x_axis is None:
        return []
    x_slope, x_offset, _, left, right, _ = x_axis
    if right - left < image.shape[1] * 0.18 or bottom - top < image.shape[0] * 0.18:
        return []

    # Search the plotting area, excluding labels and the legend.
    # The leftmost printed x tick may have been missed by OCR. The y-axis labels
    # still bound the left side of the plot, so recover points before that tick.
    x0 = max(0, round(min(left - tolerance, axis_left + tolerance)))
    y0 = max(0, round(top - tolerance))
    region = np.s_[y0:round(bottom + tolerance + 1), x0:round(right + tolerance + 1)]
    hue, colored = image_colors(image)
    hue, colored = hue[region], colored[region]
    colors = color_peaks(hue[colored], 10)
    maximum_size = max(5, min(hue.shape) * 0.12)
    dots = []
    for color in colors:
        mask = (colored & (color_distance(hue, color) <= 8)).astype(np.uint8)
        _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
        for (_, _, width, height, area), (x, y) in zip(stats[1:], centers[1:]):
            if (min(width, height) < 2 or max(width, height) > maximum_size
                    or min(width, height) * 2 < max(width, height) or area < 5):
                continue
            x += x0
            y += y0
            if x0 <= x <= right + tolerance and top - tolerance <= y <= bottom + tolerance:
                dots.append((color, x, y))
    if not dots:
        return []

    def in_legend(swatch):
        return (swatch.bottom < top or swatch.x > right + tolerance) and max(swatch.width, swatch.height) <= tolerance * 4

    names = swatch_labels(image, items, list(dict.fromkeys(color for color, _, _ in dots)),
                          in_legend, "Series")
    rows = []
    for color, x, y in sorted(dots, key=lambda dot: (dot[1], dot[2])):
        values = {"X": round(x_slope * x + x_offset, 2), "Y": round(y_slope * y + y_offset, 2)}
        rows.append({"Series": names[color], **values} if len(names) > 1 else values)
    return rows


def extract_other_chart(reader, image_bytes, chart_type):
    image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return []
    if chart_type == "Pie chart":
        return pie_rows(reader, image)
    if chart_type == "Doughnut chart":
        return pie_rows(reader, image, doughnut=True)
    if chart_type == "Line chart":
        return line_rows(reader, image)
    if chart_type == "Scatter plot":
        return scatter_rows(reader, image)
    raise ValueError(f"Unknown chart type: {chart_type}")
