from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import mobilenet_v3_small
from torchvision.ops import generalized_box_iou_loss, nms, sigmoid_focal_loss


STRIDE = 8
WEIGHTS = Path("data/weights/mobilenet_v3_small-047dcff4.pth")


def feature_block(in_channels, out_channels):
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
                         nn.BatchNorm2d(out_channels), nn.SiLU())


class FractureDetector(nn.Module):
    """MobileNetV3-Small with a three-scale feature pyramid and a dense box head."""

    def __init__(self, pretrained_path=None):
        super().__init__()
        backbone = mobilenet_v3_small(weights=None)
        if pretrained_path is not None:
            backbone.load_state_dict(torch.load(pretrained_path, map_location="cpu", weights_only=True))
        features = backbone.features
        self.early = features[:4].requires_grad_(False)
        self.middle = features[4:9]
        self.deep = features[9:12]
        self.project_low = nn.Conv2d(24, 48, 1)
        self.project_mid = nn.Conv2d(48, 48, 1)
        self.project_high = nn.Conv2d(96, 48, 1)
        self.fuse = feature_block(48, 48)
        self.objectness = nn.Sequential(feature_block(48, 32), nn.Conv2d(32, 1, 1))
        self.regression = nn.Sequential(feature_block(48, 32), nn.Conv2d(32, 4, 1))
        nn.init.constant_(self.objectness[-1].bias, -4.0)
        nn.init.zeros_(self.regression[-1].weight)
        with torch.no_grad():
            self.regression[-1].bias.copy_(torch.tensor([0.0, 0.0, 0.9, 0.9]))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def train(self, mode=True):
        super().train(mode)
        self.early.eval()
        return self

    def forward(self, gray):
        image = ((gray.float() / 255.0 - self.mean) / self.std).contiguous(
            memory_format=torch.channels_last)
        low = self.early(image)
        middle = self.middle(low)
        high = self.deep(middle)
        mid = self.project_mid(middle)
        mid = mid + F.interpolate(self.project_high(high), size=mid.shape[-2:], mode="nearest")
        feature = self.project_low(low) + F.interpolate(mid, size=low.shape[-2:], mode="nearest")
        feature = self.fuse(feature)
        return self.objectness(feature)[:, 0], self.regression(feature).permute(0, 2, 3, 1)


def grid_centers(height, width, device):
    y, x = torch.meshgrid(torch.arange(height, device=device),
                          torch.arange(width, device=device), indexing="ij")
    return torch.stack((x, y), dim=-1).float() + 0.5


def decode(regression, centers):
    center = (regression[..., :2] + centers) * STRIDE
    half_size = regression[..., 2:].clamp(-5, 5).exp() * (STRIDE / 2)
    return torch.cat((center - half_size, center + half_size), dim=-1)


def detection_loss(logits, regression, batch_boxes):
    _, grid_height, grid_width = logits.shape
    choices = {}
    for batch_id, boxes in enumerate(batch_boxes):
        for box in boxes.tolist():
            left, top, right, bottom = box
            x = (left + right) / (2 * STRIDE)
            y = (top + bottom) / (2 * STRIDE)
            column, row = int(x), int(y)
            nearest = [(row, column),
                       (row, column + (1 if x - column > 0.5 else -1)),
                       (row + (1 if y - row > 0.5 else -1), column)]
            for grid_y, grid_x in nearest:
                key = (batch_id, grid_y, grid_x)
                distance = (x - grid_x - 0.5) ** 2 + (y - grid_y - 0.5) ** 2
                if 0 <= grid_y < grid_height and 0 <= grid_x < grid_width:
                    if key not in choices or distance < choices[key][0]:
                        choices[key] = (distance, box)

    target = torch.zeros_like(logits)
    if not choices:
        return sigmoid_focal_loss(logits, target, alpha=0.5, reduction="sum")
    batch, rows, columns = torch.tensor(list(choices), dtype=torch.long, device=logits.device).T
    target[batch, rows, columns] = 1
    classification = sigmoid_focal_loss(logits, target, alpha=0.5, reduction="sum") / len(choices)

    boxes = regression.new_tensor([box for _, box in choices.values()])
    centers = torch.stack((columns, rows), dim=-1).float() + 0.5
    raw = regression[batch, rows, columns]
    sizes = (boxes[:, 2:] - boxes[:, :2]) / STRIDE
    offsets = (boxes[:, :2] + boxes[:, 2:]) / (2 * STRIDE) - centers
    encoded = torch.cat((offsets, sizes.log()), dim=-1)
    box_loss = generalized_box_iou_loss(decode(raw, centers), boxes, reduction="mean")
    box_loss = box_loss + F.smooth_l1_loss(raw, encoded, beta=0.5)
    return classification + 2.0 * box_loss


def detect(logits, regression, bounds, score_floor=0.005):
    centers = grid_centers(*logits.shape[-2:], logits.device).flatten(0, 1)
    cell_xy = centers * STRIDE
    for scores, deltas, bound in zip(logits.sigmoid(), regression, bounds, strict=True):
        left, top, right, bottom = bound
        inside = ((cell_xy[:, 0] >= left) & (cell_xy[:, 0] < right)
                  & (cell_xy[:, 1] >= top) & (cell_xy[:, 1] < bottom))
        scores = scores.flatten().masked_fill(~inside, 0)
        values, indices = scores.topk(min(150, scores.numel()))
        above = values >= score_floor
        values, indices = values[above], indices[above]
        boxes = decode(deltas.flatten(0, 1)[indices], centers[indices])
        bounds_min = boxes.new_tensor([left, top, left, top])
        bounds_max = boxes.new_tensor([right, bottom, right, bottom])
        boxes = boxes.maximum(bounds_min).minimum(bounds_max)
        valid = (boxes[:, 2:] > boxes[:, :2]).all(dim=-1)
        boxes, values = boxes[valid], values[valid]
        keep = nms(boxes, values, iou_threshold=0.45)[:50]
        yield boxes[keep], values[keep]
