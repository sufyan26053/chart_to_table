import re
from statistics import median

import cv2
import numpy as np

from grouped_chart import read_text


PERIOD = re.compile(r"\b((?:19|20)\d{2})(?:\s*[-–—]\s*((?:19|20)\d{2}|\d{2}))?\b")
PERCENT = re.compile(r"(?<!\d)(\d{1,3}(?:[.,]\d+)?)\s*%")


def radial_bands(colored):
    size = max(3, round(min(colored.shape) * 0.016) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    mask = cv2.morphologyEx(colored.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    angles = np.linspace(0, 2 * np.pi, 1440, endpoint=False)
    radii = np.arange(0.15, 0.98, 0.012)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:8]:
        (cx, cy), radius = cv2.minEnclosingCircle(contour)
        if radius < min(colored.shape) * 0.15:
            continue
        perimeter = cv2.arcLength(contour, True)
        if not perimeter or 4 * np.pi * cv2.contourArea(contour) / perimeter ** 2 < 0.76:
            continue
        xs = np.rint(cx + radius * radii[:, None] * np.cos(angles)).astype(int)
        ys = np.rint(cy + radius * radii[:, None] * np.sin(angles)).astype(int)
        if xs.min() < 0 or ys.min() < 0 or xs.max() >= colored.shape[1] or ys.max() >= colored.shape[0]:
            continue
        foreground = colored[ys, xs]
        edges = np.flatnonzero(np.diff(np.r_[False, foreground.mean(axis=1) >= 0.84, False]))
        bands = [(start, stop) for start, stop in zip(edges[::2], edges[1::2]) if stop - start >= 6]
        if len(bands) >= 2:
            return cx, cy, radius, radii, xs, ys, foreground, bands
    return None


def shared_legend(lab, colored, texts, cx, cy, radius):
    _, components, stats, _ = cv2.connectedComponentsWithStats(colored.astype(np.uint8))
    swatches = []
    for index, (x, y, width, height, area) in enumerate(stats[1:].tolist(), 1):
        if (radius * 0.022 <= min(width, height) and max(width, height) <= radius * 0.15
                and area >= width * height * 0.48 and x > cx + radius + 2
                and abs(y + height / 2 - cy) < radius * 1.02):
            patch = lab[y:y + height, x:x + width]
            pixels = patch[components[y:y + height, x:x + width] == index]
            swatches.append((x, y + height / 2, x + width, np.median(pixels, axis=0)))

    columns = [[swatch for swatch in swatches if abs(swatch[0] - other[0]) < radius * 0.055]
               for other in swatches]
    markers = sorted(max(columns, key=len, default=[]), key=lambda marker: marker[1])
    if len(markers) < 3:
        return []

    line_step = median(b[1] - a[1] for a, b in zip(markers, markers[1:]))
    grouped = [[] for _ in markers]
    for item in texts:
        if item.confidence < 0.4 or not any(char.isalpha() for char in item.content):
            continue
        closest = min(range(len(markers)), key=lambda i: abs(item.y - markers[i][1]))
        _, y, right, _ = markers[closest]
        if right - 2 <= item.left <= right + radius * 0.23 and abs(item.y - y) <= line_step * 0.55:
            grouped[closest].append(item)

    legend = []
    for index, (marker, lines) in enumerate(zip(markers, grouped), 1):
        name = " ".join(item.content for item in sorted(lines, key=lambda item: item.y))
        legend.append((name or f"Category {index}", marker[3]))
    names = [name for name, _ in legend]
    return legend if len(set(names)) == len(names) else []


def choose_periods(texts, bands, radii, cx, cy, radius):
    names = [None] * len(bands)
    for item in texts:
        match = PERIOD.search(item.content)
        if not match or item.confidence < 0.5 or abs(item.x - cx) > radius:
            continue
        position = np.hypot(item.x - cx, item.y - cy) / radius
        distances = [max(radii[start] - position, position - radii[stop - 1], 0)
                     for start, stop in bands]
        closest = int(np.argmin(distances))
        if distances[closest] < 0.22:
            title = match[1] + (f"-{match[2]}" if match[2] else "")
            if names[closest] is None or item.confidence > names[closest][0]:
                names[closest] = (item.confidence, title)

    resolved = [name[1] if name else f"Ring {index}"
                for index, name in enumerate(names, 1)]
    if len(set(resolved)) != len(resolved):
        resolved = [f"Ring {index}" for index in range(1, len(bands) + 1)]
    return [f"{name} (%)" for name in resolved]


def ring_shares(lab, palette, bounds, radii, xs, ys, foreground, texts, cx, cy, radius):
    start, stop = bounds
    # Sample inside the band to avoid anti-aliased edges and leader lines.
    interior = slice(start + 1, stop - 1)
    colors = lab[ys[interior], xs[interior]].astype(np.float32)
    distances = np.linalg.norm(colors[:, :, None, :] - palette[None, None, :, :], axis=3)
    nearest = distances.argmin(axis=2)
    valid = foreground[interior] & (distances.min(axis=2) <= 30)
    if valid.mean() < 0.78:
        return None

    votes = np.stack([((nearest == color) & valid).sum(axis=0) for color in range(len(palette))])
    angle_colors = votes.argmax(axis=0)
    known = votes.max(axis=0) > 0
    counts = np.bincount(angle_colors[known], minlength=len(palette))
    estimates = 100 * counts / counts.sum()
    printed = {}
    whole_labels = True
    for item in texts:
        if item.confidence < 0.35:
            continue
        matches = list(PERCENT.finditer(item.content))
        for match in matches:
            x = item.x
            if len(matches) > 1:
                x = item.left + (item.right - item.left) * (match.start() + match.end()) / (2 * len(item.content))
            dx, dy = x - cx, item.y - cy
            fraction = np.hypot(dx, dy) / radius
            if not radii[start] - 0.012 <= fraction <= radii[stop - 1] + 0.012:
                continue
            angle = round((np.arctan2(dy, dx) % (2 * np.pi)) * len(known) / (2 * np.pi)) % len(known)
            value = float(match[1].replace(",", "."))
            color = int(angle_colors[angle])
            if not known[angle] or abs(estimates[color] - value) > 1.3:
                continue
            whole_labels = whole_labels and value.is_integer()
            if color not in printed or item.confidence > printed[color][0]:
                printed[color] = item.confidence, value

    digits = 0 if len(printed) >= max(3, len(palette) // 2) and whole_labels else 1
    values = [printed[index][1] if index in printed else round(float(estimate), digits)
              for index, estimate in enumerate(estimates)]
    return values


def nested_ring_rows(reader, image, colored):
    geometry = radial_bands(colored)
    if geometry is None:
        return None
    cx, cy, radius, radii, xs, ys, foreground, bands = geometry
    texts = read_text(reader, image)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    legend = shared_legend(lab, colored, texts, cx, cy, radius)
    if not legend:
        return []

    names, palette = zip(*legend)
    palette = np.asarray(palette, dtype=np.float32)
    periods = choose_periods(texts, bands, radii, cx, cy, radius)
    rows = [{"Category": name} for name in names]
    dated_bands = list(zip(periods, bands))
    if all(PERIOD.match(title) for title in periods):
        dated_bands.sort(key=lambda entry: entry[0])
    for title, bounds in dated_bands:
        values = ring_shares(lab, palette, bounds, radii, xs, ys, foreground, texts, cx, cy, radius)
        if values is None:
            return []
        for row, value in zip(rows, values):
            row[title] = value
    return rows


def add_share_change(table):
    periods = [column for column in table.columns if column.endswith(" (%)")]
    if len(periods) < 2:
        return table, None
    first, last = periods[0], periods[-1]
    comparison = table.copy()
    comparison["Change (pp)"] = (comparison[last] - comparison[first]).round(1)
    return comparison, (first, last)
