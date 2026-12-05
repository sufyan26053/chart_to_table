import re
from collections import Counter
from dataclasses import dataclass
from difflib import get_close_matches
from statistics import median

import cv2
import numpy as np


@dataclass(frozen=True)
class Rectangle:
    color: int
    x: int
    y: int
    width: int
    height: int

    @property
    def right(self):
        return self.x + self.width

    @property
    def bottom(self):
        return self.y + self.height


@dataclass(frozen=True)
class Text:
    content: str
    left: float
    top: float
    right: float
    bottom: float
    confidence: float

    @property
    def x(self):
        return (self.left + self.right) / 2

    @property
    def y(self):
        return (self.top + self.bottom) / 2


def find_rectangles(image, minimum_fraction=0.003):
    hue, saturation, brightness = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    colored = (saturation >= 75) & (brightness >= 65)
    counts = np.bincount(hue[colored], minlength=180)
    kernel = np.ones((3, 3), dtype=np.uint8)
    rectangles = []
    threshold = max(8, image.shape[0] * image.shape[1] * minimum_fraction)
    while counts.max() > threshold:
        peak = int(counts.argmax())
        distance = np.abs(hue.astype(int) - peak)
        mask = (colored & (np.minimum(distance, 180 - distance) <= 8)).astype("uint8")
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        for x, y, width, height, area in stats[1:].tolist():
            if min(width, height) >= 4 and area >= width * height * 0.6:
                rectangles.append(Rectangle(peak, x, y, width, height))
        distance = np.abs(np.arange(180) - peak)
        counts[np.minimum(distance, 180 - distance) <= 12] = 0
    return rectangles


def aligned_bars(rectangles, horizontal, shape):
    extent = shape[1] if horizontal else shape[0]
    candidates = [
        rect for rect in rectangles
        if (rect.width if horizontal else rect.height) >= extent * 0.045
        and (rect.width >= rect.height if horizontal else rect.height >= rect.width)
    ]

    def edge(rect):
        return rect.x if horizontal else rect.bottom

    for reference in candidates:
        aligned = [rect for rect in candidates if abs(edge(rect) - edge(reference)) <= 3]
        colors = Counter(rect.color for rect in aligned)
        if sum(count >= 2 for count in colors.values()) >= 2:
            yield [rect for rect in aligned if colors[rect.color] >= 2]


def read_text(reader, image):
    scale = max(1, min(3, 2000 / max(image.shape[:2])))
    enlarged = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    results = reader.readtext(enlarged, text_threshold=0.55, low_text=0.3)
    items = []
    for box, content, confidence in results:
        xs, ys = zip(*box)
        items.append(Text(content.strip(), min(xs) / scale, min(ys) / scale,
                          max(xs) / scale, max(ys) / scale, confidence))
    return items


def parse_number(content):
    match = re.fullmatch(r"([0-9]+(?:[.,][0-9]+)?)(?:\s*([KMBkmb]))?\s*=?", content)
    if match is None:
        return None
    suffix = (match[2] or "").upper()
    return float(match[1].replace(",", ".")) * {"": 1, "K": 1_000, "M": 1_000_000,
                                                 "B": 1_000_000_000}[suffix]


def axis_scale(items, bars, horizontal, baseline, thickness):
    if horizontal:
        lower = max(rect.bottom for rect in bars)
        ticks = [(item.x - baseline, parse_number(item.content)) for item in items
                 if lower <= item.y < lower + thickness * 1.6]
    else:
        left = min(rect.x for rect in bars)
        ticks = [(baseline - item.y, parse_number(item.content)) for item in items
                 if left - thickness * 5 <= item.right < left]
    rates = [distance / value for distance, value in ticks
             if value and distance > thickness]
    if len(rates) < 2:
        return None
    center = median(rates)
    consistent = [rate for rate in rates if abs(rate / center - 1) < 0.10]
    return median(consistent) if len(consistent) >= 2 else None


def series_names(rectangles, series, items, bars, thickness):
    names = {}
    left = min(rect.x for rect in bars)
    right = max(rect.right for rect in bars)
    top = min(rect.y for rect in bars)
    for index, color in enumerate(series, 1):
        swatches = [rect for rect in rectangles if rect.color == color and rect not in bars
                    and rect.width <= thickness * 2 and rect.height <= thickness * 1.4
                    and (rect.bottom < top or rect.x > right or rect.right < left)]
        matches = [item for rect in swatches for item in items
                   if abs(item.y - (rect.y + rect.height / 2)) <= max(5, rect.height * 0.65)
                   and -2 <= item.left - rect.right <= thickness * 1.5
                   and any(char.isalpha() for char in item.content)]
        if not matches:
            names[color] = f"Series {index}"
            continue
        match = max(matches, key=lambda item: item.confidence)
        name = match.content.strip(":; ")
        if name.isalpha():
            title_words = [word for item in items if item.bottom < match.top
                           for word in re.findall(r"[A-Za-z]+", item.content)]
            corrections = get_close_matches(name, title_words, n=1, cutoff=0.85)
            if corrections:
                name = corrections[0]
        names[color] = name
    if len(set(names.values())) != len(names):
        return {color: f"Series {index}" for index, color in enumerate(series, 1)}
    return names


def grouped_rows(reader, image_bytes):
    image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return []
    rectangles = find_rectangles(image)
    vertical = max(aligned_bars(rectangles, False, image.shape), key=len, default=[])
    horizontal_bars = max(aligned_bars(rectangles, True, image.shape), key=len, default=[])
    horizontal = len(horizontal_bars) > len(vertical)
    bars = horizontal_bars if horizontal else vertical
    if not bars:
        return None

    items = read_text(reader, image)
    thickness = median(rect.height if horizontal else rect.width for rect in bars)
    baseline = median(rect.x if horizontal else rect.bottom for rect in bars)
    scale = axis_scale(items, bars, horizontal, baseline, thickness)
    words = [item for item in items if any(char.isalpha() for char in item.content)
             and parse_number(item.content) is None and item.confidence >= 0.35]
    if horizontal:
        labels = [item for item in words if baseline - thickness <= item.right <= baseline + 2
                  and min(rect.y for rect in bars) <= item.y <= max(rect.bottom for rect in bars)]
        labels.sort(key=lambda item: item.y)
    else:
        labels = [item for item in words if baseline - 1 <= item.top < baseline + thickness * 2.1
                  and min(rect.x for rect in bars) - thickness <= item.x
                  <= max(rect.right for rect in bars) + thickness]
        first_row = min((item.top for item in labels), default=0)
        labels = [item for item in labels if item.top - first_row <= thickness * 0.5]
        labels.sort(key=lambda item: item.x)
    if len(labels) < 2:
        return []

    series = list(dict.fromkeys(rect.color for rect in sorted(
        bars, key=lambda rect: rect.y if horizontal else rect.x)))
    names = series_names(rectangles, series, items, bars, thickness)
    results = [{"Category": label.content, **dict.fromkeys(names.values())} for label in labels]
    for rect in bars:
        coordinate = rect.y + rect.height / 2 if horizontal else rect.x + rect.width / 2
        index = min(range(len(labels)),
                    key=lambda i: abs(coordinate - (labels[i].y if horizontal else labels[i].x)))
        label_position = labels[index].y if horizontal else labels[index].x
        if abs(coordinate - label_position) > thickness * len(series) / 2:
            continue
        endpoint = rect.right - baseline if horizontal else baseline - rect.y
        stored = endpoint / scale if scale else None
        if horizontal:
            printed = [parse_number(item.content) for item in items
                       if rect.x <= item.x <= rect.right and rect.y <= item.y < rect.bottom]
            printed = [value for value in printed if value is not None]
            if len(printed) == 1 and (stored is None or abs(printed[0] - stored) <= thickness * 0.75 / scale):
                stored = printed[0]
            elif stored is not None:
                stored = round(stored / 100_000) * 100_000 if stored >= 1_000_000 else round(stored, 1)
        elif stored is not None:
            stored = round(stored)
        results[index][names[rect.color]] = stored

    return [row for row in results if any(row[name] is not None for name in names.values())]
