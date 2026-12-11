from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


@dataclass(frozen=True)
class Letterbox:
    width: int
    height: int
    size: int
    resized_width: int
    resized_height: int
    left: int
    top: int

    @classmethod
    def fit(cls, width, height, size):
        scale = size / max(width, height)
        fitted_width = max(1, round(width * scale))
        fitted_height = max(1, round(height * scale))
        return cls(width, height, size, fitted_width, fitted_height,
                   (size - fitted_width) // 2, (size - fitted_height) // 2)

    @property
    def content(self):
        return [self.left, self.top, self.left + self.resized_width,
                self.top + self.resized_height]

    def forward(self, boxes):
        scale = np.tile([self.resized_width / self.width,
                         self.resized_height / self.height], 2)
        return box_array(boxes) * scale + np.tile([self.left, self.top], 2)

    def inverse(self, boxes):
        scale = np.tile([self.width / self.resized_width,
                         self.height / self.resized_height], 2)
        restored = (box_array(boxes) - np.tile([self.left, self.top], 2)) * scale
        return np.clip(restored, 0, np.tile([self.width, self.height], 2))


def box_array(boxes):
    return np.asarray(boxes, dtype=np.float32).reshape(-1, 4)


def read_gray(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("L")).copy()


def preprocess(gray, size, mode):
    height, width = gray.shape
    mapping = Letterbox.fit(width, height, size)
    interpolation = cv2.INTER_AREA if max(gray.shape) > size else cv2.INTER_LINEAR
    resized = cv2.resize(gray, (mapping.resized_width, mapping.resized_height),
                         interpolation=interpolation)
    if mode == "clahe":
        resized = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(resized)
    elif mode != "gray":
        raise ValueError(f"Unknown preprocessing mode {mode}")
    canvas = np.zeros((size, size), dtype=np.uint8)
    left, top, right, bottom = mapping.content
    canvas[top:bottom, left:right] = resized
    return canvas, mapping


def overlay(gray, boxes, scores=None, max_edge=None, color="#5af0bb"):
    image = Image.fromarray(gray).convert("RGB")
    width, height = image.size
    if max_edge is not None:
        image.thumbnail((max_edge, max_edge))
    scale = np.tile([image.width / width, image.height / height], 2)
    draw = ImageDraw.Draw(image)
    line = max(2, round(max(image.size) / 280))
    font = ImageFont.load_default(size=max(12, line * 5))
    scaled = box_array(boxes) * scale
    for box in scaled:
        x1, y1, x2, y2 = box.tolist()
        draw.rectangle((x1, y1, x2, y2), outline=color, width=line)
    if scores is not None:
        labels = []
        label_height = font.size + 6
        step = label_height + 2
        for box, score in zip(scaled, scores, strict=True):
            x1, y1 = box[:2]
            label = f"{score:.2f}"
            label_width = draw.textlength(label, font=font) + 8
            x = max(0, min(x1, image.width - label_width))
            y = preferred = max(0, min(int(y1) - label_height, image.height - label_height))
            above = range(preferred, -1, -step)
            below = range(preferred + step, image.height - label_height + 1, step)
            for candidate in (*above, *below):
                if all(x + label_width + 1 < left or x > right + 1
                       or candidate + label_height + 1 < top or candidate > bottom + 1
                       for left, top, right, bottom in labels):
                    y = candidate
                    break
            labels.append((x, y, x + label_width, y + label_height))
            if y != preferred:
                edge = y + label_height if y < y1 else y
                draw.line((x1, y1, x, edge), fill=color, width=1)
            draw.rectangle(labels[-1], fill=color)
            draw.text((x + 4, y + 2), label, font=font, fill="#071510")
    return image


def save_image(image, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def save_grid(rows, columns, path, tile=288):
    header, band, gap = 38, 29, 8
    width = len(columns) * (tile + gap) + gap
    height = header + len(rows) * (tile + band + gap) + gap
    canvas = Image.new("RGB", (width, height), "#101922")
    draw = ImageDraw.Draw(canvas)
    title = ImageFont.load_default(size=17)
    caption = ImageFont.load_default(size=13)
    for col, label in enumerate(columns):
        draw.text((gap + col * (tile + gap), 10), label, font=title, fill="#edf5fb")
    for row, panels in enumerate(rows):
        for col, (image, label) in enumerate(panels):
            x = gap + col * (tile + gap)
            y = header + row * (tile + band + gap)
            draw.rectangle((x, y, x + tile - 1, y + tile - 1), fill="#080d12")
            image.thumbnail((tile, tile))
            canvas.paste(image, (x + (tile - image.width) // 2,
                                 y + (tile - image.height) // 2))
            draw.text((x, y + tile + 6), label, font=caption, fill="#b9cddd")
    save_image(canvas, path)
