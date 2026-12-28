from pathlib import Path
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from torch.utils.data import Dataset


class ConvDPUnit(nn.Module):
    def __init__(self, in_channels, out_channels, with_bn_relu=True):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 1, 1, 0, bias=True)
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            3,
            1,
            1,
            bias=True,
            groups=out_channels,
        )
        self.with_bn_relu = with_bn_relu
        if with_bn_relu:
            self.bn = nn.BatchNorm2d(out_channels)
            self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        if self.with_bn_relu:
            x = self.bn(x)
            x = self.relu(x)
        return x


class ConvHead(nn.Module):
    def __init__(self, in_channels, mid_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, mid_channels, 3, 2, 1, bias=True)
        self.bn = nn.BatchNorm2d(mid_channels)
        self.relu = nn.ReLU(inplace=True)
        self.proj = ConvDPUnit(mid_channels, out_channels)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return self.proj(x)


class Conv4LayerBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = ConvDPUnit(in_channels, in_channels)
        self.conv2 = ConvDPUnit(in_channels, out_channels)

    def forward(self, x):
        x = self.conv1(x)
        return self.conv2(x)


class YuNetBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.downsample_idx = {0, 2, 3, 4}
        self.out_idx = {3, 4, 5}
        self.stages = nn.ModuleList(
            [
                ConvHead(3, 16, 16),
                Conv4LayerBlock(16, 64),
                Conv4LayerBlock(64, 64),
                Conv4LayerBlock(64, 64),
                Conv4LayerBlock(64, 64),
                Conv4LayerBlock(64, 64),
            ]
        )

    def forward(self, x):
        outputs = []
        for idx, stage in enumerate(self.stages):
            x = stage(x)
            if idx in self.out_idx:
                outputs.append(x)
            if idx in self.downsample_idx:
                x = F.max_pool2d(x, 2)
        return outputs


class TFPN(nn.Module):
    def __init__(self, channels=64):
        super().__init__()
        self.lateral_convs = nn.ModuleList(
            [
                ConvDPUnit(channels, channels),
                ConvDPUnit(channels, channels),
                ConvDPUnit(channels, channels),
            ]
        )

    def forward(self, feats):
        feats = list(feats)
        for idx in range(len(feats) - 1, 0, -1):
            feats[idx] = self.lateral_convs[idx](feats[idx])
            feats[idx - 1] = feats[idx - 1] + F.interpolate(
                feats[idx],
                size=feats[idx - 1].shape[-2:],
                mode="nearest",
            )
        feats[0] = self.lateral_convs[0](feats[0])
        return feats


class YuNetHead(nn.Module):
    def __init__(
        self,
        num_classes,
        in_channels=64,
        feat_channels=64,
        shared_stacked_convs=1,
        stacked_convs=0,
        strides=(8, 16, 32),
    ):
        super().__init__()
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.feat_channels = feat_channels
        self.shared_stacked_convs = shared_stacked_convs
        self.stacked_convs = stacked_convs
        self.strides = strides

        if shared_stacked_convs > 0:
            self.shared_convs = nn.ModuleList()
        if stacked_convs > 0:
            self.cls_convs = nn.ModuleList()
            self.reg_convs = nn.ModuleList()

        self.cls_preds = nn.ModuleList()
        self.bbox_preds = nn.ModuleList()
        self.obj_preds = nn.ModuleList()

        for _ in strides:
            if shared_stacked_convs > 0:
                layers = []
                for idx in range(shared_stacked_convs):
                    channels = in_channels if idx == 0 else feat_channels
                    layers.append(ConvDPUnit(channels, feat_channels))
                self.shared_convs.append(nn.Sequential(*layers))

            if stacked_convs > 0:
                cls_layers = []
                reg_layers = []
                for idx in range(stacked_convs):
                    channels = (
                        in_channels
                        if idx == 0 and shared_stacked_convs == 0
                        else feat_channels
                    )
                    cls_layers.append(ConvDPUnit(channels, feat_channels))
                    reg_layers.append(ConvDPUnit(channels, feat_channels))
                self.cls_convs.append(nn.Sequential(*cls_layers))
                self.reg_convs.append(nn.Sequential(*reg_layers))

            channels = (
                in_channels
                if stacked_convs == 0 and shared_stacked_convs == 0
                else feat_channels
            )
            self.cls_preds.append(ConvDPUnit(channels, num_classes, False))
            self.bbox_preds.append(ConvDPUnit(channels, 4, False))
            self.obj_preds.append(ConvDPUnit(channels, 1, False))

    def forward(self, feats):
        if self.shared_stacked_convs > 0:
            feats = [conv(feat) for feat, conv in zip(feats, self.shared_convs)]

        if self.stacked_convs > 0:
            cls_feats = [conv(feat) for feat, conv in zip(feats, self.cls_convs)]
            reg_feats = [conv(feat) for feat, conv in zip(feats, self.reg_convs)]
        else:
            cls_feats = feats
            reg_feats = feats

        cls_scores = [conv(feat) for feat, conv in zip(cls_feats, self.cls_preds)]
        bbox_preds = [conv(feat) for feat, conv in zip(reg_feats, self.bbox_preds)]
        objectnesses = [conv(feat) for feat, conv in zip(reg_feats, self.obj_preds)]
        return cls_scores, bbox_preds, objectnesses


class YuNetNDetector(nn.Module):
    def __init__(self, num_classes, dropout_p=0.0):
        super().__init__()
        self.backbone = YuNetBackbone()
        self.neck = TFPN(64)
        self.dropout = nn.Dropout2d(p=dropout_p) if dropout_p > 0 else nn.Identity()
        self.head = YuNetHead(num_classes=num_classes)
        self._init_weights()

    def _init_weights(self):
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                if layer.bias is not None:
                    nn.init.xavier_normal_(layer.weight.data)
                    layer.bias.data.fill_(0.02)
                else:
                    layer.weight.data.normal_(0, 0.01)
            elif isinstance(layer, nn.BatchNorm2d):
                layer.weight.data.fill_(1)
                layer.bias.data.zero_()

    def extract_feat(self, x):
        return [self.dropout(feat) for feat in self.neck(self.backbone(x))]

    def forward(self, x):
        return self.head(self.extract_feat(x))


def yunet_n_detector(num_classes, dropout_p=0.0):
    return YuNetNDetector(num_classes, dropout_p=dropout_p)


class ConservativePhotometricAugmentation:
    def __init__(
        self,
        brightness=0.10,
        contrast=0.10,
        saturation=0.08,
        hue=0.02,
        gamma=0.10,
        blur_p=0.05,
        grayscale_p=0.02,
        dropout_p=0.05,
        dropout_max_holes=2,
        dropout_size=(0.04, 0.10),
    ):
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation
        self.hue = hue
        self.gamma = gamma
        self.blur_p = blur_p
        self.grayscale_p = grayscale_p
        self.dropout_p = dropout_p
        self.dropout_max_holes = dropout_max_holes
        self.dropout_size = dropout_size

    def __call__(self, image):
        if self.brightness > 0:
            image = ImageEnhance.Brightness(image).enhance(
                random.uniform(1.0 - self.brightness, 1.0 + self.brightness)
            )
        if self.contrast > 0:
            image = ImageEnhance.Contrast(image).enhance(
                random.uniform(1.0 - self.contrast, 1.0 + self.contrast)
            )
        if self.saturation > 0:
            image = ImageEnhance.Color(image).enhance(
                random.uniform(1.0 - self.saturation, 1.0 + self.saturation)
            )
        if self.hue > 0:
            image = self._adjust_hue(image, random.uniform(-self.hue, self.hue))
        if self.gamma > 0:
            image = self._adjust_gamma(image, random.uniform(1.0 - self.gamma, 1.0 + self.gamma))
        if random.random() < self.blur_p:
            image = image.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.1, 0.6)))
        if random.random() < self.grayscale_p:
            image = ImageOps.grayscale(image).convert("RGB")
        if random.random() < self.dropout_p:
            image = self._coarse_dropout(image)
        return image

    @staticmethod
    def _adjust_hue(image, factor):
        hsv = np.asarray(image.convert("HSV"), dtype=np.uint8).copy()
        shift = int(round(factor * 255))
        hsv[..., 0] = (hsv[..., 0].astype(np.int16) + shift) % 256
        return Image.fromarray(hsv, mode="HSV").convert("RGB")

    @staticmethod
    def _adjust_gamma(image, gamma):
        inv_gamma = 1.0 / max(gamma, 1e-6)
        table = [min(255, int(((value / 255.0) ** inv_gamma) * 255.0)) for value in range(256)]
        return image.point(table * 3)

    def _coarse_dropout(self, image):
        array = np.asarray(image, dtype=np.uint8).copy()
        height, width = array.shape[:2]
        holes = random.randint(1, self.dropout_max_holes)
        min_ratio, max_ratio = self.dropout_size
        fill = np.array(array.reshape(-1, 3).mean(axis=0), dtype=np.uint8)

        for _ in range(holes):
            hole_w = max(1, int(width * random.uniform(min_ratio, max_ratio)))
            hole_h = max(1, int(height * random.uniform(min_ratio, max_ratio)))
            x1 = random.randint(0, max(0, width - hole_w))
            y1 = random.randint(0, max(0, height - hole_h))
            array[y1 : y1 + hole_h, x1 : x1 + hole_w] = fill

        return Image.fromarray(array, mode="RGB")


class ConservativeSpatialAugmentation:
    def __init__(
        self,
        img_size,
        horizontal_flip_p=0.5,
        shift_limit=0.04,
        scale_limit=0.10,
        rotate_limit=3,
        affine_p=0.4,
        crop_p=0.15,
        crop_erosion_rate=0.10,
        min_visibility=0.30,
    ):
        try:
            import albumentations as A
            import cv2
        except ImportError as exc:
            raise ImportError("Install albumentations and opencv-python to use spatial augmentation") from exc

        width, height = normalize_image_size(img_size)
        self.transform = A.Compose(
            [
                A.HorizontalFlip(p=horizontal_flip_p),
                A.ShiftScaleRotate(
                    shift_limit=shift_limit,
                    scale_limit=scale_limit,
                    rotate_limit=rotate_limit,
                    border_mode=cv2.BORDER_CONSTANT,
                    p=affine_p,
                ),
                A.RandomSizedBBoxSafeCrop(
                    height=height,
                    width=width,
                    erosion_rate=crop_erosion_rate,
                    p=crop_p,
                ),
            ],
            bbox_params=A.BboxParams(
                format="yolo",
                label_fields=["class_labels"],
                min_visibility=min_visibility,
            ),
        )

    def __call__(self, image, boxes_xywh, labels):
        augmented = self.transform(
            image=image,
            bboxes=boxes_xywh.tolist(),
            class_labels=labels.tolist(),
        )
        image = augmented["image"]
        boxes_xywh = torch.tensor(augmented["bboxes"], dtype=torch.float32)
        if boxes_xywh.numel() == 0:
            boxes_xywh = boxes_xywh.reshape(0, 4)
        else:
            boxes_xywh = boxes_xywh.reshape(-1, 4)
        labels = torch.tensor(augmented["class_labels"], dtype=torch.long)
        return image, boxes_xywh, labels


class YoloDetectionDataset(Dataset):
    def __init__(
        self,
        image_dir,
        label_dir=None,
        img_size=640,
        image_extensions=None,
        image_transform=None,
        bbox_transform=None,
    ):
        self.image_dir = Path(image_dir)
        self.label_dir = Path(label_dir) if label_dir is not None else self.image_dir.parent / "labels"
        self.image_size = normalize_image_size(img_size)
        self.image_extensions = image_extensions or (".jpg", ".jpeg", ".png", ".bmp", ".webp")
        self.image_transform = image_transform
        self.bbox_transform = bbox_transform
        self.images = sorted(
            path
            for path in self.image_dir.rglob("*")
            if path.suffix.lower() in self.image_extensions
        )
        if not self.images:
            raise ValueError(f"No images found in {self.image_dir}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image_path = self.images[index]
        image = Image.open(image_path).convert("RGB")
        original_size = image.size
        image = image.resize(self.image_size, Image.BILINEAR)

        label_path = self.label_dir / image_path.relative_to(self.image_dir).with_suffix(".txt")
        labels, boxes_xywh = read_yolo_label(label_path)

        if self.bbox_transform is not None:
            image, boxes_xywh, labels = self.bbox_transform(
                np.asarray(image, dtype=np.uint8),
                boxes_xywh,
                labels,
            )
            image = Image.fromarray(image, mode="RGB")

        if self.image_transform is not None:
            image = self.image_transform(image)
        image = np.asarray(image, dtype=np.float32) / 255.0
        image = torch.from_numpy(image).permute(2, 0, 1)

        boxes_xyxy = yolo_xywh_to_xyxy(boxes_xywh)

        target = {
            "labels": labels,
            "boxes_xywh": boxes_xywh,
            "boxes": boxes_xyxy,
            "image_path": str(image_path),
            "original_size": original_size,
            "image_size": self.image_size,
        }
        return image, target


class WiderPersonDetectionDataset(Dataset):
    def __init__(
        self,
        root,
        split,
        img_size=640,
        image_transform=None,
        bbox_transform=None,
    ):
        self.root = Path(root)
        self.split = split
        self.image_dir = self.root / "Images"
        self.annotation_dir = self.root / "Annotations"
        self.image_size = normalize_image_size(img_size)
        self.image_transform = image_transform
        self.bbox_transform = bbox_transform

        split_path = self.root / f"{split}.txt"
        if not split_path.is_file():
            raise FileNotFoundError(split_path)

        self.image_ids = [
            image_id.strip()
            for image_id in split_path.read_text(encoding="utf-8").splitlines()
            if image_id.strip()
        ]
        self.images = [self.image_dir / f"{image_id}.jpg" for image_id in self.image_ids]

        missing_images = [path for path in self.images if not path.is_file()]
        if missing_images:
            raise FileNotFoundError(missing_images[0])

        if split != "test":
            missing_annotations = [
                image_id
                for image_id in self.image_ids
                if not (self.annotation_dir / f"{image_id}.jpg.txt").is_file()
            ]
            if missing_annotations:
                raise FileNotFoundError(
                    self.annotation_dir / f"{missing_annotations[0]}.jpg.txt"
                )

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, index):
        image_id = self.image_ids[index]
        image_path = self.images[index]
        image = Image.open(image_path).convert("RGB")
        original_size = image.size
        labels, boxes_xywh, ignore_boxes_xywh = self._read_annotations(image_id, original_size)
        image = image.resize(self.image_size, Image.BILINEAR)

        if self.bbox_transform is not None:
            transform_boxes = torch.cat((boxes_xywh, ignore_boxes_xywh), dim=0)
            transform_labels = torch.cat(
                (labels, torch.full((len(ignore_boxes_xywh),), -1, dtype=torch.long))
            )
            image, transform_boxes, transform_labels = self.bbox_transform(
                np.asarray(image, dtype=np.uint8),
                transform_boxes,
                transform_labels,
            )
            positive_mask = transform_labels >= 0
            labels = transform_labels[positive_mask]
            boxes_xywh = transform_boxes[positive_mask]
            ignore_boxes_xywh = transform_boxes[~positive_mask]
            image = Image.fromarray(image, mode="RGB")

        if self.image_transform is not None:
            image = self.image_transform(image)
        image = np.asarray(image, dtype=np.float32) / 255.0
        image = torch.from_numpy(image).permute(2, 0, 1)

        return image, {
            "labels": labels,
            "boxes_xywh": boxes_xywh,
            "boxes": yolo_xywh_to_xyxy(boxes_xywh),
            "ignore_boxes": yolo_xywh_to_xyxy(ignore_boxes_xywh),
            "image_id": image_id,
            "image_path": str(image_path),
            "original_size": original_size,
            "image_size": self.image_size,
        }

    def _read_annotations(self, image_id, original_size):
        annotation_path = self.annotation_dir / f"{image_id}.jpg.txt"
        if not annotation_path.is_file():
            empty_boxes = torch.zeros((0, 4), dtype=torch.float32)
            return torch.zeros(0, dtype=torch.long), empty_boxes, empty_boxes.clone()

        lines = annotation_path.read_text(encoding="utf-8").splitlines()
        width, height = original_size
        boxes = []
        ignore_boxes = []

        for line in lines[1:]:
            values = line.split()
            if len(values) != 5:
                continue
            class_id, x1, y1, x2, y2 = map(float, values)
            class_id = int(class_id)
            if class_id not in (1, 2, 3, 4, 5):
                continue

            x1 = min(max(x1, 0.0), float(width))
            y1 = min(max(y1, 0.0), float(height))
            x2 = min(max(x2, 0.0), float(width))
            y2 = min(max(y2, 0.0), float(height))
            if x2 <= x1 or y2 <= y1:
                continue

            box = (
                (x1 + x2) / (2.0 * width),
                (y1 + y2) / (2.0 * height),
                (x2 - x1) / width,
                (y2 - y1) / height,
            )
            if class_id in (1, 2, 3):
                boxes.append(box)
            else:
                ignore_boxes.append(box)

        boxes_xywh = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        ignore_boxes_xywh = torch.tensor(ignore_boxes, dtype=torch.float32).reshape(-1, 4)
        labels = torch.zeros(len(boxes), dtype=torch.long)
        return labels, boxes_xywh, ignore_boxes_xywh


def normalize_image_size(img_size):
    if isinstance(img_size, int):
        return img_size, img_size
    if len(img_size) != 2:
        raise ValueError("img_size must be an int or a (width, height) pair")
    width, height = img_size
    return int(width), int(height)


def read_yolo_label(label_path):
    if not label_path.exists() or label_path.stat().st_size == 0:
        return torch.zeros(0, dtype=torch.long), torch.zeros((0, 4), dtype=torch.float32)

    rows = []
    with label_path.open("r", encoding="utf-8") as file:
        for line in file:
            values = line.strip().split()
            if len(values) < 5:
                continue
            values = [float(value) for value in values]
            class_id = values[0]
            if class_id < 0 or not class_id.is_integer():
                continue
            if len(values) == 5:
                rows.append(values)
                continue
            if len(values) < 7 or len(values) % 2 == 0:
                continue

            points = values[1:]
            if not all(0.0 <= point <= 1.0 for point in points):
                continue
            xs = points[0::2]
            ys = points[1::2]
            x_min = min(xs)
            y_min = min(ys)
            x_max = max(xs)
            y_max = max(ys)
            if x_max <= x_min or y_max <= y_min:
                continue
            rows.append(
                [
                    class_id,
                    (x_min + x_max) * 0.5,
                    (y_min + y_max) * 0.5,
                    x_max - x_min,
                    y_max - y_min,
                ]
            )

    if not rows:
        return torch.zeros(0, dtype=torch.long), torch.zeros((0, 4), dtype=torch.float32)

    data = torch.tensor(rows, dtype=torch.float32)
    labels = data[:, 0].long()
    boxes_xywh = data[:, 1:5]
    valid = (
        (boxes_xywh[:, 2] > 0)
        & (boxes_xywh[:, 3] > 0)
        & (boxes_xywh[:, 0] - boxes_xywh[:, 2] * 0.5 >= -1e-6)
        & (boxes_xywh[:, 1] - boxes_xywh[:, 3] * 0.5 >= -1e-6)
        & (boxes_xywh[:, 0] + boxes_xywh[:, 2] * 0.5 <= 1 + 1e-6)
        & (boxes_xywh[:, 1] + boxes_xywh[:, 3] * 0.5 <= 1 + 1e-6)
    )
    return labels[valid], boxes_xywh[valid]


def yolo_xywh_to_xyxy(boxes):
    if boxes.numel() == 0:
        return boxes.reshape(0, 4)

    cx, cy, width, height = boxes.unbind(dim=1)
    x1 = cx - width * 0.5
    y1 = cy - height * 0.5
    x2 = cx + width * 0.5
    y2 = cy + height * 0.5
    return torch.stack((x1, y1, x2, y2), dim=1).clamp(0.0, 1.0)


def yolo_collate_fn(batch):
    images, targets = zip(*batch)
    return torch.stack(images, dim=0), list(targets)


def flatten_yunet_outputs(outputs):
    cls_scores, bbox_preds, objectnesses = outputs
    cls_scores = [
        pred.permute(0, 2, 3, 1).reshape(pred.shape[0], -1, pred.shape[1])
        for pred in cls_scores
    ]
    bbox_preds = [
        pred.permute(0, 2, 3, 1).reshape(pred.shape[0], -1, 4)
        for pred in bbox_preds
    ]
    objectnesses = [
        pred.permute(0, 2, 3, 1).reshape(pred.shape[0], -1, 1)
        for pred in objectnesses
    ]
    return torch.cat(cls_scores, dim=1), torch.cat(bbox_preds, dim=1), torch.cat(objectnesses, dim=1)


def make_grid_priors(feature_shapes, strides, device=None, dtype=torch.float32):
    priors = []
    for (height, width), stride in zip(feature_shapes, strides):
        ys, xs = torch.meshgrid(
            torch.arange(height, device=device, dtype=dtype),
            torch.arange(width, device=device, dtype=dtype),
            indexing="ij",
        )
        centers = torch.stack((xs, ys), dim=-1).reshape(-1, 2) * stride
        stride_tensor = torch.full((centers.shape[0], 1), stride, device=device, dtype=dtype)
        priors.append(torch.cat((centers, stride_tensor, stride_tensor), dim=1))
    return torch.cat(priors, dim=0)


def decode_yunet_boxes(bbox_preds, priors):
    centers = bbox_preds[..., :2] * priors[:, 2:] + priors[:, :2]
    sizes = bbox_preds[..., 2:].exp() * priors[:, 2:]
    half_sizes = sizes * 0.5
    return torch.cat((centers - half_sizes, centers + half_sizes), dim=-1)


"""

from YuNet_n_detect import YuNetNDetector, YoloDetectionDataset, yolo_collate_fn

model = YuNetNDetector(num_classes=NUM_CLASSES).to(DEVICE)

dataset = YoloDetectionDataset(
    image_dir="dataset/images/train",
    label_dir="dataset/labels/train",
    img_size=640
)

"""
