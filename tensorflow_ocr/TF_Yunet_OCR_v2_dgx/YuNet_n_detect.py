from pathlib import Path
import random

import numpy as np
import tensorflow as tf
from PIL import Image, ImageEnhance, ImageFilter, ImageOps


@tf.keras.utils.register_keras_serializable(package="YuNet")
class ConvDPUnit(tf.keras.layers.Layer):
    def __init__(self, in_channels, out_channels, with_bn_relu=True, **kwargs):
        super().__init__(**kwargs)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.with_bn_relu = with_bn_relu
        self.conv1 = tf.keras.layers.Conv2D(
            out_channels, 1, use_bias=True,
            kernel_initializer=tf.keras.initializers.VarianceScaling(
                scale=1.0, mode="fan_avg", distribution="untruncated_normal"
            ),
            bias_initializer=tf.keras.initializers.Constant(0.02),
        )
        self.conv2 = tf.keras.layers.DepthwiseConv2D(
            3, padding="same", use_bias=True,
            depthwise_initializer=tf.keras.initializers.RandomNormal(
                stddev=(2.0 / (9 * (1 + out_channels))) ** 0.5
            ),
            bias_initializer=tf.keras.initializers.Constant(0.02),
        )
        if with_bn_relu:
            self.bn = tf.keras.layers.BatchNormalization(momentum=0.9, epsilon=1e-5)
            self.relu = tf.keras.layers.ReLU()

    def call(self, x, training=None):
        x = self.conv2(self.conv1(x))
        if self.with_bn_relu:
            x = self.relu(self.bn(x, training=training))
        return x

    def get_config(self):
        return {
            **super().get_config(),
            "in_channels": self.in_channels,
            "out_channels": self.out_channels,
            "with_bn_relu": self.with_bn_relu,
        }


@tf.keras.utils.register_keras_serializable(package="YuNet")
class ConvHead(tf.keras.layers.Layer):
    def __init__(self, in_channels, mid_channels, out_channels, **kwargs):
        super().__init__(**kwargs)
        self.in_channels = in_channels
        self.mid_channels = mid_channels
        self.out_channels = out_channels
        self.pad = tf.keras.layers.ZeroPadding2D(1)
        self.conv = tf.keras.layers.Conv2D(
            mid_channels, 3, strides=2, padding="valid", use_bias=True,
            kernel_initializer=tf.keras.initializers.VarianceScaling(
                scale=1.0, mode="fan_avg", distribution="untruncated_normal"
            ),
            bias_initializer=tf.keras.initializers.Constant(0.02),
        )
        self.bn = tf.keras.layers.BatchNormalization(momentum=0.9, epsilon=1e-5)
        self.relu = tf.keras.layers.ReLU()
        self.proj = ConvDPUnit(mid_channels, out_channels)

    def call(self, x, training=None):
        x = self.conv(self.pad(x))
        x = self.relu(self.bn(x, training=training))
        return self.proj(x, training=training)

    def get_config(self):
        return {
            **super().get_config(),
            "in_channels": self.in_channels,
            "mid_channels": self.mid_channels,
            "out_channels": self.out_channels,
        }


@tf.keras.utils.register_keras_serializable(package="YuNet")
class Conv4LayerBlock(tf.keras.layers.Layer):
    def __init__(self, in_channels, out_channels, **kwargs):
        super().__init__(**kwargs)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.conv1 = ConvDPUnit(in_channels, in_channels)
        self.conv2 = ConvDPUnit(in_channels, out_channels)

    def call(self, x, training=None):
        return self.conv2(self.conv1(x, training=training), training=training)

    def get_config(self):
        return {
            **super().get_config(),
            "in_channels": self.in_channels,
            "out_channels": self.out_channels,
        }


@tf.keras.utils.register_keras_serializable(package="YuNet")
class YuNetBackbone(tf.keras.layers.Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.downsample_idx = {0, 2, 3, 4}
        self.out_idx = {3, 4, 5}
        self.stages = [
            ConvHead(3, 16, 16),
            Conv4LayerBlock(16, 64),
            Conv4LayerBlock(64, 64),
            Conv4LayerBlock(64, 64),
            Conv4LayerBlock(64, 64),
            Conv4LayerBlock(64, 64),
        ]
        self.pool = tf.keras.layers.MaxPooling2D(pool_size=2, strides=2, padding="valid")

    def call(self, x, training=None):
        outputs = []
        for idx, stage in enumerate(self.stages):
            x = stage(x, training=training)
            if idx in self.out_idx:
                outputs.append(x)
            if idx in self.downsample_idx:
                x = self.pool(x)
        return outputs


@tf.keras.utils.register_keras_serializable(package="YuNet")
class TFPN(tf.keras.layers.Layer):
    def __init__(self, channels=64, **kwargs):
        super().__init__(**kwargs)
        self.channels = channels
        self.lateral_convs = [ConvDPUnit(channels, channels) for _ in range(3)]

    def call(self, feats, training=None):
        feats = list(feats)
        for idx in range(len(feats) - 1, 0, -1):
            feats[idx] = self.lateral_convs[idx](feats[idx], training=training)
            feats[idx - 1] = feats[idx - 1] + tf.raw_ops.ResizeNearestNeighbor(
                images=feats[idx], size=tf.shape(feats[idx - 1])[1:3],
                align_corners=False, half_pixel_centers=False,
            )
        feats[0] = self.lateral_convs[0](feats[0], training=training)
        return feats

    def get_config(self):
        return {**super().get_config(), "channels": self.channels}


@tf.keras.utils.register_keras_serializable(package="YuNet")
class YuNetHead(tf.keras.layers.Layer):
    def __init__(
        self, num_classes, in_channels=64, feat_channels=64,
        shared_stacked_convs=1, stacked_convs=0, strides=(8, 16, 32), **kwargs,
    ):
        super().__init__(**kwargs)
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.feat_channels = feat_channels
        self.shared_stacked_convs = shared_stacked_convs
        self.stacked_convs = stacked_convs
        self.strides = tuple(strides)
        self.shared_convs = []
        self.cls_convs = []
        self.reg_convs = []
        self.cls_preds = []
        self.bbox_preds = []
        self.obj_preds = []

        for _ in self.strides:
            if shared_stacked_convs > 0:
                self.shared_convs.append(tf.keras.Sequential([
                    ConvDPUnit(in_channels if idx == 0 else feat_channels, feat_channels)
                    for idx in range(shared_stacked_convs)
                ]))
            if stacked_convs > 0:
                channels = in_channels if shared_stacked_convs == 0 else feat_channels
                self.cls_convs.append(tf.keras.Sequential([
                    ConvDPUnit(channels if idx == 0 else feat_channels, feat_channels)
                    for idx in range(stacked_convs)
                ]))
                self.reg_convs.append(tf.keras.Sequential([
                    ConvDPUnit(channels if idx == 0 else feat_channels, feat_channels)
                    for idx in range(stacked_convs)
                ]))
            channels = in_channels if stacked_convs == shared_stacked_convs == 0 else feat_channels
            self.cls_preds.append(ConvDPUnit(channels, num_classes, False))
            self.bbox_preds.append(ConvDPUnit(channels, 4, False))
            self.obj_preds.append(ConvDPUnit(channels, 1, False))

    def call(self, feats, training=None):
        if self.shared_stacked_convs > 0:
            feats = [conv(feat, training=training) for feat, conv in zip(feats, self.shared_convs)]
        if self.stacked_convs > 0:
            cls_feats = [conv(feat, training=training) for feat, conv in zip(feats, self.cls_convs)]
            reg_feats = [conv(feat, training=training) for feat, conv in zip(feats, self.reg_convs)]
        else:
            cls_feats = feats
            reg_feats = feats
        return (
            [conv(feat, training=training) for feat, conv in zip(cls_feats, self.cls_preds)],
            [conv(feat, training=training) for feat, conv in zip(reg_feats, self.bbox_preds)],
            [conv(feat, training=training) for feat, conv in zip(reg_feats, self.obj_preds)],
        )

    def get_config(self):
        return {
            **super().get_config(), "num_classes": self.num_classes,
            "in_channels": self.in_channels, "feat_channels": self.feat_channels,
            "shared_stacked_convs": self.shared_stacked_convs,
            "stacked_convs": self.stacked_convs, "strides": self.strides,
        }


@tf.keras.utils.register_keras_serializable(package="YuNet")
class YuNetNDetector(tf.keras.Model):
    def __init__(self, num_classes, dropout_p=0.0, **kwargs):
        super().__init__(**kwargs)
        self.num_classes = num_classes
        self.dropout_p = dropout_p
        self.backbone = YuNetBackbone()
        self.neck = TFPN(64)
        self.dropout = tf.keras.layers.SpatialDropout2D(dropout_p)
        self.head = YuNetHead(num_classes=num_classes)

    def build(self, input_shape):
        self.call(tf.keras.Input(batch_shape=input_shape, dtype=self.compute_dtype), training=False)
        super().build(input_shape)

    def extract_feat(self, x, training=None):
        return [
            self.dropout(feat, training=training)
            for feat in self.neck(self.backbone(x, training=training), training=training)
        ]

    def call(self, x, training=None):
        return self.head(self.extract_feat(x, training=training), training=training)

    def get_config(self):
        return {
            **super().get_config(), "num_classes": self.num_classes,
            "dropout_p": self.dropout_p,
        }


def yunet_n_detector(num_classes, dropout_p=0.0):
    return YuNetNDetector(num_classes, dropout_p=dropout_p)


class ConservativePhotometricAugmentation:
    def __init__(
        self, brightness=0.10, contrast=0.10, saturation=0.08, hue=0.02,
        gamma=0.10, blur_p=0.05, grayscale_p=0.02, dropout_p=0.05,
        dropout_max_holes=2, dropout_size=(0.04, 0.10),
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
            array[y1:y1 + hole_h, x1:x1 + hole_w] = fill
        return Image.fromarray(array, mode="RGB")


class ConservativeSpatialAugmentation:
    def __init__(
        self, img_size, horizontal_flip_p=0.5, shift_limit=0.04, scale_limit=0.10,
        rotate_limit=3, affine_p=0.4, crop_p=0.15, crop_erosion_rate=0.10,
        min_visibility=0.30,
    ):
        import albumentations as A
        import cv2

        width, height = normalize_image_size(img_size)
        self.transform = A.Compose(
            [
                A.HorizontalFlip(p=horizontal_flip_p),
                A.ShiftScaleRotate(
                    shift_limit=shift_limit, scale_limit=scale_limit,
                    rotate_limit=rotate_limit, border_mode=cv2.BORDER_CONSTANT, p=affine_p,
                ),
                A.RandomSizedBBoxSafeCrop(
                    height=height, width=width, erosion_rate=crop_erosion_rate, p=crop_p,
                ),
            ],
            bbox_params=A.BboxParams(
                format="yolo", label_fields=["class_labels"], min_visibility=min_visibility,
            ),
        )

    def __call__(self, image, boxes_xywh, labels):
        augmented = self.transform(
            image=image, bboxes=np.asarray(boxes_xywh).tolist(),
            class_labels=np.asarray(labels).tolist(),
        )
        return (
            augmented["image"],
            tf.reshape(tf.convert_to_tensor(augmented["bboxes"], dtype=tf.float32), (-1, 4)),
            tf.cast(tf.convert_to_tensor(augmented["class_labels"]), tf.int64),
        )


class YoloDetectionDataset:
    def __init__(
        self, image_dir, label_dir=None, img_size=640, image_extensions=None,
        image_transform=None, bbox_transform=None,
    ):
        self.image_dir = Path(image_dir)
        self.label_dir = Path(label_dir) if label_dir is not None else self.image_dir.parent / "labels"
        self.image_size = normalize_image_size(img_size)
        self.image_extensions = image_extensions or (".jpg", ".jpeg", ".png", ".bmp", ".webp")
        self.image_transform = image_transform
        self.bbox_transform = bbox_transform
        self.images = sorted(
            path for path in self.image_dir.rglob("*")
            if path.suffix.lower() in self.image_extensions
        )
        if not self.images:
            raise ValueError(f"No images found in {self.image_dir}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image_path = self.images[index]
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        original_size = image.size
        image = image.resize(self.image_size, Image.Resampling.BILINEAR)
        label_path = self.label_dir / image_path.relative_to(self.image_dir).with_suffix(".txt")
        labels, boxes_xywh = read_yolo_label(label_path)
        if self.bbox_transform is not None:
            image, boxes_xywh, labels = self.bbox_transform(
                np.asarray(image, dtype=np.uint8), boxes_xywh, labels,
            )
            image = Image.fromarray(image, mode="RGB")
        if self.image_transform is not None:
            image = self.image_transform(image)
        image = tf.convert_to_tensor(np.asarray(image, dtype=np.float32) / 255.0)
        return image, {
            "labels": labels, "boxes_xywh": boxes_xywh,
            "boxes": yolo_xywh_to_xyxy(boxes_xywh), "image_path": str(image_path),
            "original_size": original_size, "image_size": self.image_size,
        }


class WiderPersonDetectionDataset:
    def __init__(
        self, root, split, img_size=640, image_transform=None, bbox_transform=None,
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
            image_id.strip() for image_id in split_path.read_text(encoding="utf-8").splitlines()
            if image_id.strip()
        ]
        self.images = [self.image_dir / f"{image_id}.jpg" for image_id in self.image_ids]
        for image_id, image_path in zip(self.image_ids, self.images):
            if not image_path.is_file():
                raise FileNotFoundError(image_path)
            annotation_path = self.annotation_dir / f"{image_id}.jpg.txt"
            if split != "test" and not annotation_path.is_file():
                raise FileNotFoundError(annotation_path)

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, index):
        image_id = self.image_ids[index]
        image_path = self.images[index]
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        original_size = image.size
        labels, boxes_xywh, ignore_boxes_xywh = self._read_annotations(image_id, original_size)
        image = image.resize(self.image_size, Image.Resampling.BILINEAR)
        if self.bbox_transform is not None:
            transform_boxes = tf.concat((boxes_xywh, ignore_boxes_xywh), axis=0)
            transform_labels = tf.concat((
                labels, tf.fill((tf.shape(ignore_boxes_xywh)[0],), tf.constant(-1, tf.int64)),
            ), axis=0)
            image, transform_boxes, transform_labels = self.bbox_transform(
                np.asarray(image, dtype=np.uint8), transform_boxes, transform_labels,
            )
            positive_mask = transform_labels >= 0
            labels = tf.boolean_mask(transform_labels, positive_mask)
            boxes_xywh = tf.boolean_mask(transform_boxes, positive_mask)
            ignore_boxes_xywh = tf.boolean_mask(transform_boxes, ~positive_mask)
            image = Image.fromarray(image, mode="RGB")
        if self.image_transform is not None:
            image = self.image_transform(image)
        image = tf.convert_to_tensor(np.asarray(image, dtype=np.float32) / 255.0)
        return image, {
            "labels": labels, "boxes_xywh": boxes_xywh,
            "boxes": yolo_xywh_to_xyxy(boxes_xywh),
            "ignore_boxes": yolo_xywh_to_xyxy(ignore_boxes_xywh),
            "image_id": image_id, "image_path": str(image_path),
            "original_size": original_size, "image_size": self.image_size,
        }

    def _read_annotations(self, image_id, original_size):
        annotation_path = self.annotation_dir / f"{image_id}.jpg.txt"
        if not annotation_path.is_file():
            return tf.zeros((0,), tf.int64), tf.zeros((0, 4)), tf.zeros((0, 4))
        width, height = original_size
        boxes = []
        ignore_boxes = []
        for line in annotation_path.read_text(encoding="utf-8").splitlines()[1:]:
            values = line.split()
            if len(values) != 5:
                continue
            class_id, x1, y1, x2, y2 = map(float, values)
            class_id = int(class_id)
            if class_id not in (1, 2, 3, 4, 5):
                continue
            x1, x2 = np.clip((x1, x2), 0.0, width)
            y1, y2 = np.clip((y1, y2), 0.0, height)
            if x2 <= x1 or y2 <= y1:
                continue
            box = (
                (x1 + x2) / (2.0 * width), (y1 + y2) / (2.0 * height),
                (x2 - x1) / width, (y2 - y1) / height,
            )
            (boxes if class_id in (1, 2, 3) else ignore_boxes).append(box)
        return (
            tf.zeros((len(boxes),), tf.int64),
            tf.reshape(tf.convert_to_tensor(boxes, tf.float32), (-1, 4)),
            tf.reshape(tf.convert_to_tensor(ignore_boxes, tf.float32), (-1, 4)),
        )


def normalize_image_size(img_size):
    if isinstance(img_size, int):
        return img_size, img_size
    if len(img_size) != 2:
        raise ValueError("img_size must be an int or a (width, height) pair")
    width, height = img_size
    return int(width), int(height)


def read_yolo_label(label_path):
    label_path = Path(label_path)
    if not label_path.exists() or label_path.stat().st_size == 0:
        return tf.zeros((0,), tf.int64), tf.zeros((0, 4), tf.float32)
    rows = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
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
        xs, ys = points[0::2], points[1::2]
        x_min, x_max, y_min, y_max = min(xs), max(xs), min(ys), max(ys)
        if x_max <= x_min or y_max <= y_min:
            continue
        rows.append([
            class_id, (x_min + x_max) * 0.5, (y_min + y_max) * 0.5,
            x_max - x_min, y_max - y_min,
        ])
    data = np.asarray(rows, dtype=np.float32).reshape(-1, 5)
    boxes = data[:, 1:5]
    valid = (
        (boxes[:, 2] > 0) & (boxes[:, 3] > 0)
        & (boxes[:, 0] - boxes[:, 2] * 0.5 >= -1e-6)
        & (boxes[:, 1] - boxes[:, 3] * 0.5 >= -1e-6)
        & (boxes[:, 0] + boxes[:, 2] * 0.5 <= 1 + 1e-6)
        & (boxes[:, 1] + boxes[:, 3] * 0.5 <= 1 + 1e-6)
    )
    return (
        tf.convert_to_tensor(data[valid, 0].astype(np.int64)),
        tf.convert_to_tensor(boxes[valid]),
    )


def yolo_xywh_to_xyxy(boxes):
    boxes = tf.reshape(tf.convert_to_tensor(boxes, dtype=tf.float32), (-1, 4))
    centers, half_sizes = boxes[:, :2], boxes[:, 2:] * 0.5
    return tf.clip_by_value(tf.concat((centers - half_sizes, centers + half_sizes), axis=1), 0.0, 1.0)


def yolo_collate_fn(batch):
    images, targets = zip(*batch)
    return tf.stack(images, axis=0), list(targets)


def flatten_yunet_outputs(outputs):
    return tuple(
        tf.concat([
            tf.reshape(pred, (tf.shape(pred)[0], -1, tf.shape(pred)[-1]))
            for pred in predictions
        ], axis=1)
        for predictions in outputs
    )


def make_grid_priors(feature_shapes, strides, dtype=tf.float32):
    priors = []
    for shape, stride in zip(feature_shapes, strides):
        height, width = shape[0], shape[1]
        ys, xs = tf.meshgrid(tf.range(height), tf.range(width), indexing="ij")
        centers = tf.cast(tf.reshape(tf.stack((xs, ys), axis=-1), (-1, 2)), dtype) * stride
        stride_tensor = tf.fill((tf.shape(centers)[0], 2), tf.cast(stride, dtype))
        priors.append(tf.concat((centers, stride_tensor), axis=1))
    return tf.concat(priors, axis=0)


def decode_yunet_boxes(bbox_preds, priors):
    centers = bbox_preds[..., :2] * priors[:, 2:] + priors[:, :2]
    half_sizes = tf.exp(bbox_preds[..., 2:]) * priors[:, 2:] * 0.5
    return tf.concat((centers - half_sizes, centers + half_sizes), axis=-1)
