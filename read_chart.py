from statistics import median

import cv2
import numpy as np

from grouped_chart import grouped_rows


def read_items(reader, image_bytes):
    items = []
    for box, text, confidence in reader.readtext(image_bytes):
        xs, ys = zip(*box)
        items.append((text.strip(), float(sum(xs) / 4), float(sum(ys) / 4),
                      float(max(ys) - min(ys)), confidence))
    return items


def category_row(items, tolerance):
    words = [item for item in items if any(char.isalpha() for char in item[0])]
    candidates = [[item for item in words if abs(item[2] - word[2]) <= tolerance]
                  for word in words]
    best = max(candidates, key=lambda row: (len(row), median(item[2] for item in row)),
               default=[])
    return sorted(best, key=lambda item: item[1])


def estimate_bar_values(image_bytes, labels, ticks, spacing, tolerance):
    if len(ticks) < 3:
        return []

    tick_values = [int(item[0]) for item in ticks]
    if len(set(tick_values)) < 3:
        return []
    tick_y = [item[2] for item in ticks]
    slope, zero_y = np.polyfit(tick_values, tick_y, 1)
    if slope >= 0 or max(abs(y - (slope * value + zero_y))
                         for value, y in zip(tick_values, tick_y)) > tolerance:
        return []

    image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or not 0 < zero_y < image.shape[0]:
        return []

    start = round(zero_y - max(3, tolerance / 2))
    band = max(2, round(spacing * 0.06))
    offset = round(spacing * 0.42)
    rows = []

    for label, x, *_ in labels:
        center = round(x)
        if not 0 <= center - offset - band or center + offset + band >= image.shape[1]:
            return []

        def color_strip(column):
            return np.median(image[:start + 1, column - band:column + band + 1], axis=1)

        bar = color_strip(center)
        left = color_strip(center - offset)
        right = color_strip(center + offset)
        contrast = np.minimum(np.linalg.norm(bar - left, axis=1),
                              np.linalg.norm(bar - right, axis=1))
        top = start
        while top > 0 and contrast[top] >= 35:
            top -= 1
        value = round((zero_y - top - 1) / -slope, 1) if top < start else None
        rows.append({"Category": label, "Value": value})

    return rows if any(row["Value"] is not None for row in rows) else []


def extract_rows(reader, image_bytes):
    grouped = grouped_rows(reader, image_bytes)
    if grouped is not None:
        return grouped

    items = read_items(reader, image_bytes)
    if not items:
        return []

    tolerance = max(6, median(item[3] for item in items) * 0.5)
    labels = category_row(items, tolerance)
    if len(labels) < 2:
        return []

    spacing = min(right[1] - left[1] for left, right in zip(labels, labels[1:]))
    if spacing <= 0:
        return []

    numbers = [item for item in items
               if item[0].isdecimal() and item[2] < labels[0][2] - tolerance]
    printed = []
    for label, x, *_ in labels:
        matches = [int(item[0]) for item in numbers if abs(item[1] - x) < spacing * 0.3]
        printed.append({"Category": label, "Value": matches[0] if len(matches) == 1 else None})
    if all(row["Value"] is not None for row in printed):
        return printed

    ticks = [item for item in numbers if item[1] < labels[0][1] - spacing * 0.5
             and item[3] <= tolerance * 3 and item[4] >= 0.35]
    estimated = estimate_bar_values(image_bytes, labels, ticks, spacing, tolerance)
    if not estimated:
        return printed if any(row["Value"] is not None for row in printed) else []

    for row, estimate in zip(printed, estimated):
        if row["Value"] is None:
            row["Value"] = estimate["Value"]
    return printed
