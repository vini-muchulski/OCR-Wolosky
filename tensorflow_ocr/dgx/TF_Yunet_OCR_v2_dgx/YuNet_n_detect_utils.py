import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tensorflow as tf

from tensorflow_ocr.dgx.TF_Yunet_OCR_v2_dgx.YuNet_n_detect import (
    decode_yunet_boxes,
    flatten_yunet_outputs,
    make_grid_priors,
    normalize_image_size,
)

try:
    from tqdm.auto import tqdm as _tqdm
except ImportError:
    _tqdm = None


@dataclass(frozen=True)
class AssignResult:
    num_gts: tf.Tensor
    gt_inds: tf.Tensor
    max_overlaps: tf.Tensor
    labels: tf.Tensor


class SimOTAAssigner:
    def __init__(self, center_radius=2.5, candidate_topk=10, iou_weight=3.0, cls_weight=1.0):
        self.center_radius = center_radius
        self.candidate_topk = candidate_topk
        self.iou_weight = iou_weight
        self.cls_weight = cls_weight

    def assign(self, pred_scores, priors, decoded_bboxes, gt_bboxes, gt_labels, eps=1e-7):
        pred_scores = tf.stop_gradient(tf.cast(pred_scores, tf.float32))
        priors = tf.stop_gradient(tf.cast(priors, tf.float32))
        decoded_bboxes = tf.stop_gradient(tf.cast(decoded_bboxes, tf.float32))
        gt_bboxes = tf.stop_gradient(tf.cast(gt_bboxes, tf.float32))
        gt_labels = tf.stop_gradient(tf.cast(gt_labels, tf.int64))
        num_gt = tf.shape(gt_bboxes)[0]
        num_bboxes = tf.shape(decoded_bboxes)[0]
        valid_mask, in_boxes_and_center = self.get_in_gt_and_in_center_info(priors, gt_bboxes)
        valid_boxes = tf.boolean_mask(decoded_bboxes, valid_mask)
        valid_scores = tf.boolean_mask(pred_scores, valid_mask)

        def empty_assignment():
            return (
                tf.zeros((num_bboxes,), tf.int64),
                tf.zeros((num_bboxes,), tf.float32),
                tf.fill((num_bboxes,), tf.constant(-1, tf.int64)),
            )

        def match_assignment():
            pairwise_ious = bbox_overlaps(valid_boxes, gt_bboxes)
            iou_cost = -tf.math.log(pairwise_ious + eps)
            one_hot = tf.one_hot(gt_labels, tf.shape(pred_scores)[-1], dtype=tf.float32)
            scores = tf.sqrt(valid_scores[:, None, :])
            cls_cost = -tf.reduce_sum(
                one_hot[None] * tf.maximum(tf.math.log(scores), -100.0)
                + (1.0 - one_hot[None])
                * tf.maximum(tf.math.log1p(-scores), -100.0),
                axis=-1,
            )
            cost = (
                cls_cost * self.cls_weight + iou_cost * self.iou_weight
                + tf.cast(~in_boxes_and_center, tf.float32) * 100000.0
            )
            matched_ious, matched_gt, foreground_mask = self.dynamic_k_matching(
                cost, pairwise_ious, num_gt, valid_mask,
            )
            indices = tf.cast(tf.where(foreground_mask), tf.int32)
            gt_inds = tf.scatter_nd(indices, tf.cast(matched_gt + 1, tf.int64), (num_bboxes,))
            labels = tf.tensor_scatter_nd_update(
                tf.fill((num_bboxes,), tf.constant(-1, tf.int64)),
                indices, tf.gather(gt_labels, matched_gt),
            )
            overlaps = tf.tensor_scatter_nd_update(
                tf.fill((num_bboxes,), tf.constant(-100000.0)), indices, matched_ious,
            )
            return gt_inds, overlaps, labels

        gt_inds, overlaps, labels = tf.cond(
            (num_gt > 0) & (num_bboxes > 0) & (tf.shape(valid_boxes)[0] > 0),
            match_assignment, empty_assignment,
        )
        return AssignResult(num_gt, gt_inds, overlaps, labels)

    def get_in_gt_and_in_center_info(self, priors, gt_bboxes):
        x, y = priors[:, 0:1], priors[:, 1:2]
        deltas = tf.stack((
            x - gt_bboxes[:, 0], y - gt_bboxes[:, 1],
            gt_bboxes[:, 2] - x, gt_bboxes[:, 3] - y,
        ), axis=-1)
        in_boxes = tf.reduce_min(deltas, axis=-1) > 0
        centers = (gt_bboxes[:, :2] + gt_bboxes[:, 2:]) * 0.5
        radius = self.center_radius * priors[:, None, 2:]
        center_deltas = tf.concat((
            priors[:, None, :2] - (centers[None] - radius),
            centers[None] + radius - priors[:, None, :2],
        ), axis=-1)
        in_centers = tf.reduce_min(center_deltas, axis=-1) > 0
        valid_mask = tf.reduce_any(in_boxes | in_centers, axis=1)
        return valid_mask, tf.boolean_mask(in_boxes & in_centers, valid_mask)

    def dynamic_k_matching(self, cost, pairwise_ious, num_gt, valid_mask):
        candidate_topk = tf.minimum(self.candidate_topk, tf.shape(pairwise_ious)[0])
        topk_ious = tf.math.top_k(tf.transpose(pairwise_ious), k=candidate_topk).values
        dynamic_ks = tf.maximum(tf.cast(tf.reduce_sum(topk_ious, axis=1), tf.int32), 1)
        sorted_indices = tf.argsort(cost, axis=0, stable=True)
        ranks = tf.argsort(sorted_indices, axis=0, stable=True)
        matching = ranks < dynamic_ks[None]
        conflicts = tf.reduce_sum(tf.cast(matching, tf.int32), axis=1) > 1
        best_gt = tf.argmin(cost, axis=1, output_type=tf.int32)
        best_matches = tf.one_hot(best_gt, num_gt, on_value=True, off_value=False)
        matching = tf.where(conflicts[:, None], best_matches, matching)
        foreground = tf.reduce_any(matching, axis=1)
        matched_gt = tf.argmax(tf.cast(matching, tf.int32), axis=1, output_type=tf.int32)
        matched_ious = tf.reduce_sum(tf.cast(matching, pairwise_ious.dtype) * pairwise_ious, axis=1)
        foreground_mask = tf.tensor_scatter_nd_update(
            tf.zeros_like(valid_mask), tf.where(valid_mask), foreground,
        )
        return (
            tf.boolean_mask(matched_ious, foreground),
            tf.boolean_mask(matched_gt, foreground),
            foreground_mask,
        )


def eiou_loss(pred, target, smooth_point=0.1, eps=1e-7, reduction="none"):
    px1, py1, px2, py2 = tf.unstack(pred, axis=1)
    tx1, ty1, tx2, ty2 = tf.unstack(target, axis=1)
    ex1, ey1 = tf.minimum(px1, tx1), tf.minimum(py1, ty1)
    ix1, iy1 = tf.maximum(px1, tx1), tf.maximum(py1, ty1)
    ix2, iy2 = tf.minimum(px2, tx2), tf.minimum(py2, ty2)
    xmin, ymin = tf.minimum(ix1, ix2), tf.minimum(iy1, iy2)
    xmax, ymax = tf.maximum(ix1, ix2), tf.maximum(iy1, iy2)
    intersection = (
        (ix2 - ex1) * (iy2 - ey1) + (xmin - ex1) * (ymin - ey1)
        - (ix1 - ex1) * (ymax - ey1) - (xmax - ex1) * (iy1 - ey1)
    )
    union = (px2 - px1) * (py2 - py1) + (tx2 - tx1) * (ty2 - ty1) - intersection + eps
    ious = 1.0 - intersection / union
    smooth_sign = tf.stop_gradient(tf.cast(ious < smooth_point, pred.dtype))
    loss = (
        0.5 * smooth_sign * tf.square(ious) / smooth_point
        + (1.0 - smooth_sign) * (ious - 0.5 * smooth_point)
    )
    if reduction == "none":
        return loss
    if reduction == "mean":
        return tf.reduce_mean(loss)
    if reduction == "sum":
        return tf.reduce_sum(loss)
    raise ValueError(f"Unsupported reduction: {reduction}")


def bbox_overlaps(bboxes1, bboxes2, eps=1e-6):
    lt = tf.maximum(bboxes1[:, None, :2], bboxes2[None, :, :2])
    rb = tf.minimum(bboxes1[:, None, 2:], bboxes2[None, :, 2:])
    wh = tf.maximum(rb - lt, 0.0)
    overlap = wh[..., 0] * wh[..., 1]
    area1 = tf.reduce_prod(bboxes1[:, 2:] - bboxes1[:, :2], axis=1)
    area2 = tf.reduce_prod(bboxes2[:, 2:] - bboxes2[:, :2], axis=1)
    return overlap / (area1[:, None] + area2[None] - overlap + eps)


class YuNetYoloCriterion(tf.Module):
    def __init__(
        self, num_classes, img_size=None, strides=(8, 16, 32), box_weight=5.0,
        cls_weight=1.0, obj_weight=1.0, assigner=None,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.image_size = normalize_image_size(img_size) if img_size is not None else None
        self.strides = tuple(strides)
        self.box_weight = box_weight
        self.cls_weight = cls_weight
        self.obj_weight = obj_weight
        self.assigner = assigner or SimOTAAssigner(center_radius=2.5)

    def __call__(self, outputs, targets):
        feature_shapes = [tf.shape(score)[1:3] for score in outputs[0]]
        flat_cls, flat_bbox, flat_obj = (
            tf.cast(value, tf.float32) for value in flatten_yunet_outputs(outputs)
        )
        priors = make_grid_priors(feature_shapes, self.strides, dtype=flat_bbox.dtype)
        decoded_boxes = decode_yunet_boxes(flat_bbox, priors)
        tf.debugging.assert_equal(tf.shape(flat_cls)[0], len(targets))
        assigned_targets = [
            self._get_target_single(
                tf.stop_gradient(flat_cls[idx]),
                tf.stop_gradient(flat_obj[idx, :, 0]), priors,
                tf.stop_gradient(decoded_boxes[idx]), target,
                self._infer_image_size(feature_shapes),
            )
            for idx, target in enumerate(targets)
        ]
        pos_masks = tf.concat([target["pos_mask"] for target in assigned_targets], axis=0)
        cls_targets = tf.concat([target["cls_target"] for target in assigned_targets], axis=0)
        obj_targets = tf.concat([target["obj_target"] for target in assigned_targets], axis=0)
        obj_valid_masks = tf.concat([target["obj_valid_mask"] for target in assigned_targets], axis=0)
        bbox_targets = tf.concat([target["bbox_target"] for target in assigned_targets], axis=0)
        num_pos = tf.add_n([target["num_pos"] for target in assigned_targets])
        normalizer = tf.maximum(tf.cast(num_pos, tf.float32), 1.0)
        flat_cls_all = tf.reshape(flat_cls, (-1, self.num_classes))
        flat_obj_all = tf.reshape(flat_obj, (-1, 1))
        decoded_boxes_all = tf.reshape(decoded_boxes, (-1, 4))
        loss_obj = tf.reduce_sum(tf.nn.sigmoid_cross_entropy_with_logits(
            labels=tf.boolean_mask(obj_targets, obj_valid_masks),
            logits=tf.boolean_mask(flat_obj_all, obj_valid_masks),
        )) / normalizer * self.obj_weight

        def positive_losses():
            loss_cls = tf.reduce_sum(tf.nn.sigmoid_cross_entropy_with_logits(
                labels=cls_targets, logits=tf.boolean_mask(flat_cls_all, pos_masks),
            )) / normalizer * self.cls_weight
            loss_bbox = eiou_loss(
                tf.boolean_mask(decoded_boxes_all, pos_masks), bbox_targets, reduction="sum",
            ) / normalizer * self.box_weight
            return loss_cls, loss_bbox

        def empty_losses():
            zero = tf.reduce_sum(flat_cls_all) * 0.0
            return zero, zero

        loss_cls, loss_bbox = tf.cond(tf.reduce_any(pos_masks), positive_losses, empty_losses)
        return {
            "loss": loss_obj + loss_cls + loss_bbox,
            "loss_obj": tf.stop_gradient(loss_obj),
            "loss_cls": tf.stop_gradient(loss_cls),
            "loss_bbox": tf.stop_gradient(loss_bbox),
        }

    def _get_target_single(
        self, cls_pred, objectness, priors, decoded_boxes, target, default_image_size,
    ):
        boxes = self._target_boxes_to_pixels(target, default_image_size, cls_pred.dtype)
        ignore_boxes = self._target_boxes_to_pixels(
            target, default_image_size, cls_pred.dtype, key="ignore_boxes",
        )
        obj_valid_mask = self._objectness_valid_mask(priors, ignore_boxes)
        labels = tf.cast(target["labels"], tf.int64)
        valid = (labels >= 0) & (labels < self.num_classes)
        boxes = tf.boolean_mask(boxes, valid)
        labels = tf.boolean_mask(labels, valid)
        offset_priors = tf.concat((priors[:, :2] + priors[:, 2:] * 0.5, priors[:, 2:]), axis=1)
        assignment = self.assigner.assign(
            tf.sigmoid(cls_pred) * tf.sigmoid(objectness[:, None]),
            offset_priors, decoded_boxes, boxes, labels,
        )
        pos_mask = assignment.gt_inds > 0
        pos_indices = tf.where(pos_mask)
        assigned_gt = tf.boolean_mask(assignment.gt_inds, pos_mask) - 1
        pos_labels = tf.gather(labels, assigned_gt)
        pos_ious = tf.cast(tf.boolean_mask(assignment.max_overlaps, pos_mask), cls_pred.dtype)
        cls_target = tf.one_hot(pos_labels, self.num_classes, dtype=cls_pred.dtype) * pos_ious[:, None]
        obj_target = tf.cast(pos_mask[:, None], cls_pred.dtype)
        obj_valid_mask = tf.tensor_scatter_nd_update(
            obj_valid_mask, pos_indices, tf.ones((tf.shape(pos_indices)[0],), tf.bool),
        )
        return {
            "pos_mask": pos_mask, "cls_target": tf.stop_gradient(cls_target),
            "obj_target": obj_target, "obj_valid_mask": obj_valid_mask,
            "bbox_target": tf.stop_gradient(tf.gather(boxes, assigned_gt)),
            "num_pos": tf.reduce_sum(tf.cast(pos_mask, tf.int32)),
        }

    def _target_boxes_to_pixels(self, target, default_image_size, dtype, key="boxes"):
        boxes = tf.cast(tf.reshape(target.get(key, tf.zeros((0, 4))), (-1, 4)), dtype)
        image_size = self._target_image_size(target, default_image_size)
        scale = tf.cast(tf.gather(image_size, (0, 1, 0, 1)), dtype)
        return boxes * scale

    @staticmethod
    def _objectness_valid_mask(priors, ignore_boxes):
        centers = priors[:, :2] + priors[:, 2:] * 0.5
        inside = tf.reduce_all(
            (centers[:, None] >= ignore_boxes[None, :, :2])
            & (centers[:, None] <= ignore_boxes[None, :, 2:]), axis=-1,
        )
        return ~tf.reduce_any(inside, axis=1)

    def _target_image_size(self, target, default_image_size):
        return tf.convert_to_tensor(target.get("image_size", self.image_size or default_image_size))

    def _infer_image_size(self, feature_shapes):
        return tf.stack((feature_shapes[0][1], feature_shapes[0][0])) * self.strides[0]


def nms(boxes, scores, iou_threshold):
    return tf.image.non_max_suppression(
        tf.gather(boxes, (1, 0, 3, 2), axis=1), scores,
        max_output_size=tf.shape(boxes)[0], iou_threshold=iou_threshold,
    )


def batched_nms(boxes, scores, labels, iou_threshold):
    def select_indices():
        span = tf.reduce_max(boxes) - tf.reduce_min(boxes) + 1.0
        offsets = tf.cast(labels, boxes.dtype) * span
        return nms(boxes + offsets[:, None], scores, iou_threshold)

    return tf.cond(
        tf.shape(boxes)[0] > 0, select_indices, lambda: tf.zeros((0,), tf.int32),
    )


def postprocess_yunet_outputs(
    outputs, img_size=None, strides=(8, 16, 32), score_threshold=0.05,
    nms_iou_threshold=0.45, max_detections=100, pre_nms_topk=1000,
):
    feature_shapes = [tf.shape(score)[1:3] for score in outputs[0]]
    flat_cls, flat_bbox, flat_obj = (
        tf.cast(value, tf.float32) for value in flatten_yunet_outputs(outputs)
    )
    priors = make_grid_priors(feature_shapes, strides, dtype=flat_bbox.dtype)
    image_size = normalize_image_size(img_size) if img_size is not None else infer_image_size(feature_shapes, strides)
    boxes = clamp_boxes(decode_yunet_boxes(flat_bbox, priors), image_size)
    class_scores = tf.sigmoid(flat_cls)
    object_scores = tf.sigmoid(flat_obj[..., 0])
    results = []
    for image_boxes, image_cls, image_obj in zip(
        tf.unstack(boxes), tf.unstack(class_scores), tf.unstack(object_scores),
    ):
        scores = tf.reduce_max(image_cls, axis=1) * image_obj
        labels = tf.argmax(image_cls, axis=1, output_type=tf.int64)
        keep = scores >= score_threshold
        image_boxes = tf.boolean_mask(image_boxes, keep)
        image_scores = tf.boolean_mask(scores, keep)
        image_labels = tf.boolean_mask(labels, keep)
        if pre_nms_topk > 0:
            indices = tf.math.top_k(
                image_scores, k=tf.minimum(tf.size(image_scores), pre_nms_topk),
            ).indices
            image_boxes = tf.gather(image_boxes, indices)
            image_scores = tf.gather(image_scores, indices)
            image_labels = tf.gather(image_labels, indices)
        indices = batched_nms(image_boxes, image_scores, image_labels, nms_iou_threshold)
        if max_detections > 0:
            indices = indices[:max_detections]
        results.append({
            "boxes": tf.stop_gradient(tf.gather(image_boxes, indices)),
            "scores": tf.stop_gradient(tf.gather(image_scores, indices)),
            "labels": tf.gather(image_labels, indices),
        })
    return results


def export_widerperson_predictions(
    model, loader, output_dir, img_size=None, score_threshold=0.001,
    nms_iou_threshold=0.45, max_detections=1000, pre_nms_topk=5000,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_width, model_height = normalize_image_size(img_size)
    for images, targets in loader:
        detections = postprocess_yunet_outputs(
            model(images, training=False), img_size=img_size,
            score_threshold=score_threshold, nms_iou_threshold=nms_iou_threshold,
            max_detections=max_detections, pre_nms_topk=pre_nms_topk,
        )
        for detection, target in zip(detections, targets):
            original_width, original_height = target["original_size"]
            scale = np.array((original_width / model_width, original_height / model_height) * 2)
            boxes = _to_numpy(detection["boxes"]) * scale
            scores = _to_numpy(detection["scores"])
            lines = [str(len(scores))]
            lines.extend(
                f"{x1:.2f} {y1:.2f} {x2:.2f} {y2:.2f} {score:.8f}"
                for (x1, y1, x2, y2), score in zip(boxes.tolist(), scores.tolist())
            )
            output_path = output_dir / f'{target["image_id"]}.txt'
            output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def targets_to_metric_format(targets, img_size=None):
    metric_targets = []
    for target in targets:
        image_size = normalize_image_size(img_size if img_size is not None else target["image_size"])
        scale = np.array((image_size[0], image_size[1]) * 2, dtype=np.float32)
        metric_targets.append({
            "boxes": _to_numpy(target["boxes"]).astype(np.float32) * scale,
            "labels": _to_numpy(target["labels"]).astype(np.int64),
        })
    return metric_targets


def evaluate_detection_map(
    model, loader, img_size=None, score_threshold=0.05, nms_iou_threshold=0.45,
    max_detections=100, pre_nms_topk=1000, max_batches=None, desc=None,
):
    predictions, targets = collect_detection_results(
        model, loader, img_size=img_size, score_threshold=score_threshold,
        nms_iou_threshold=nms_iou_threshold, max_detections=max_detections,
        pre_nms_topk=pre_nms_topk, max_batches=max_batches, desc=desc,
    )
    return compute_map(predictions, targets, max_detections=max_detections)


def collect_detection_results(
    model, loader, img_size=None, score_threshold=0.05, nms_iou_threshold=0.45,
    max_detections=100, pre_nms_topk=1000, max_batches=None, desc=None,
):
    predictions, targets = [], []
    pbar = _tqdm(loader, desc=desc, leave=True) if desc is not None and _tqdm is not None else None
    iterable = pbar if pbar is not None else loader
    for batch_idx, (images, batch_targets) in enumerate(iterable):
        if max_batches is not None and batch_idx >= max_batches:
            break
        predictions.extend(postprocess_yunet_outputs(
            model(images, training=False), img_size=img_size,
            score_threshold=score_threshold, nms_iou_threshold=nms_iou_threshold,
            max_detections=max_detections, pre_nms_topk=pre_nms_topk,
        ))
        targets.extend(targets_to_metric_format(batch_targets, img_size))
    if pbar is not None:
        pbar.close()
    return predictions, targets


def evaluate_detection_report(
    model, loader, class_names, img_size=None, score_threshold=0.05,
    nms_iou_threshold=0.45, max_detections=100, pre_nms_topk=1000,
    report_iou_threshold=0.50,
):
    predictions, targets = collect_detection_results(
        model, loader, img_size=img_size, score_threshold=score_threshold,
        nms_iou_threshold=nms_iou_threshold, max_detections=max_detections,
        pre_nms_topk=pre_nms_topk,
    )
    metrics = compute_map(predictions, targets, max_detections=max_detections, class_metrics=True)
    report = detection_classification_report(
        predictions, targets, class_names, iou_threshold=report_iou_threshold,
    )
    if all(key in metrics for key in ("classes", "map_per_class", "mar_100_per_class")):
        for class_id, class_map, class_mar in zip(
            metrics["classes"], metrics["map_per_class"], metrics["mar_100_per_class"],
        ):
            row = report[int(class_id)]
            row["coco_map_50_95"] = float(class_map)
            row["coco_mar_100"] = float(class_mar)
    return metrics, report


def detection_classification_report(predictions, targets, class_names, iou_threshold=0.50):
    iou_thresholds = [round(0.50 + 0.05 * idx, 2) for idx in range(10)]
    report = []
    for class_idx, class_name in enumerate(class_names):
        tp, fp, support = detection_outcomes_for_class(predictions, targets, class_idx, iou_threshold)
        true_positives, false_positives = int(tp.sum()), int(fp.sum())
        precision = true_positives / max(true_positives + false_positives, 1)
        recall = true_positives / max(support, 1)
        aps = [
            average_precision_for_class(predictions, targets, class_idx, threshold)
            for threshold in iou_thresholds
        ]
        report.append({
            "class_id": class_idx, "class_name": class_name, "support": support,
            "predictions": true_positives + false_positives,
            "true_positives": true_positives, "false_positives": false_positives,
            "false_negatives": support - true_positives, "precision": precision,
            "recall": recall, "f1_score": 2.0 * precision * recall / max(precision + recall, 1e-12),
            "ap50": aps[0], "ap75": aps[5], "map_50_95": sum(aps) / len(aps),
            "coco_map_50_95": None, "coco_mar_100": None,
        })
    return report


def summarize_detection_report(report):
    supported = [row for row in report if row["support"] > 0]
    total_support = sum(row["support"] for row in report)
    true_positives = sum(row["true_positives"] for row in report)
    false_positives = sum(row["false_positives"] for row in report)
    false_negatives = sum(row["false_negatives"] for row in report)
    precision = true_positives / max(true_positives + false_positives, 1)
    recall = true_positives / max(true_positives + false_negatives, 1)
    summary = {
        "classes_with_support": len(supported), "support": total_support,
        "predictions": sum(row["predictions"] for row in report),
        "true_positives": true_positives, "false_positives": false_positives,
        "false_negatives": false_negatives, "micro_precision": precision,
        "micro_recall": recall, "micro_f1_score": 2.0 * precision * recall / max(precision + recall, 1e-12),
    }
    for metric in ("precision", "recall", "f1_score", "ap50", "ap75", "map_50_95"):
        summary[f"macro_{metric}"] = sum(row[metric] for row in supported) / max(len(supported), 1)
        summary[f"weighted_{metric}"] = sum(
            row[metric] * row["support"] for row in supported
        ) / max(total_support, 1)
    return summary


def infer_image_size(feature_shapes, strides):
    height, width = feature_shapes[0][0], feature_shapes[0][1]
    return tf.stack((width * strides[0], height * strides[0]))


def clamp_boxes(boxes, image_size):
    width, height = tf.unstack(tf.cast(image_size, boxes.dtype))
    limits = tf.stack((width, height, width, height))
    return tf.minimum(tf.maximum(boxes, 0.0), limits)


def compute_map(predictions, targets, max_detections=100, class_metrics=False):
    from faster_coco_eval import COCO, COCOeval_faster

    classes = sorted({
        int(label) for target in targets for label in _to_numpy(target["labels"]).tolist()
    })
    if not classes:
        return {"map": 0.0, "map_50": 0.0, "map_75": 0.0}
    images = [{"id": idx + 1} for idx in range(len(targets))]
    categories = [{"id": label + 1, "name": str(label)} for label in classes]
    annotations, detections = [], []
    for image_idx, target in enumerate(targets, 1):
        for box, label in zip(_to_numpy(target["boxes"]), _to_numpy(target["labels"])):
            x1, y1, x2, y2 = map(float, box)
            width, height = max(x2 - x1, 0.0), max(y2 - y1, 0.0)
            annotations.append({
                "id": len(annotations) + 1, "image_id": image_idx,
                "category_id": int(label) + 1, "bbox": [x1, y1, width, height],
                "area": width * height, "iscrowd": 0,
            })
    for image_idx, prediction in enumerate(predictions, 1):
        for box, label, score in zip(
            _to_numpy(prediction["boxes"]), _to_numpy(prediction["labels"]),
            _to_numpy(prediction["scores"]),
        ):
            x1, y1, x2, y2 = map(float, box)
            detections.append({
                "image_id": image_idx, "category_id": int(label) + 1,
                "bbox": [x1, y1, max(x2 - x1, 0.0), max(y2 - y1, 0.0)],
                "score": float(score),
            })
    ground_truth = COCO()
    ground_truth.dataset = {
        "info": {}, "images": images, "categories": categories, "annotations": annotations,
    }
    ground_truth.createIndex()
    if detections:
        detected = ground_truth.loadRes(detections)
    else:
        detected = COCO()
        detected.dataset = {"images": images, "categories": categories, "annotations": []}
        detected.createIndex()
    evaluator = COCOeval_faster(ground_truth, detected, "bbox")
    evaluator.params.maxDets = [1, min(10, max_detections), max_detections]
    evaluator.evaluate()
    evaluator.accumulate()
    precision = evaluator.eval["precision"]
    recall = evaluator.eval["recall"]
    result = {
        "map": _mean_valid_precision(precision[:, :, :, 0, -1]),
        "map_50": _mean_valid_precision(precision[0, :, :, 0, -1]),
        "map_75": _mean_valid_precision(precision[5, :, :, 0, -1]),
        "map_small": _mean_valid_precision(precision[:, :, :, 1, -1]),
        "map_medium": _mean_valid_precision(precision[:, :, :, 2, -1]),
        "map_large": _mean_valid_precision(precision[:, :, :, 3, -1]),
        "mar_1": _mean_valid_precision(recall[:, :, 0, 0]),
        "mar_10": _mean_valid_precision(recall[:, :, 0, 1]),
        "mar_100": _mean_valid_precision(recall[:, :, 0, -1]),
        "mar_small": _mean_valid_precision(recall[:, :, 1, -1]),
        "mar_medium": _mean_valid_precision(recall[:, :, 2, -1]),
        "mar_large": _mean_valid_precision(recall[:, :, 3, -1]),
    }
    if class_metrics:
        result.update({
            "classes": np.asarray(classes, dtype=np.int64),
            "map_per_class": np.asarray([
                _mean_valid_precision(precision[:, :, idx, 0, -1]) for idx in range(len(classes))
            ]),
            "mar_100_per_class": np.asarray([
                _mean_valid_precision(recall[:, idx, 0, -1]) for idx in range(len(classes))
            ]),
        })
    return result


def _mean_valid_precision(values):
    values = np.asarray(values)
    valid = values[values >= 0]
    return float(valid.mean()) if valid.size else 0.0


def average_precision_for_class(predictions, targets, class_idx, iou_threshold):
    tp, fp, num_gt = detection_outcomes_for_class(predictions, targets, class_idx, iou_threshold)
    if num_gt == 0 or tp.size == 0:
        return 0.0
    precision = np.cumsum(tp) / np.maximum(np.cumsum(tp + fp), 1e-9)
    return voc_ap(np.cumsum(tp) / num_gt, precision)


def detection_outcomes_for_class(predictions, targets, class_idx, iou_threshold):
    gt_by_image, detections = {}, []
    num_gt = 0
    for image_idx, target in enumerate(targets):
        boxes = _to_numpy(target["boxes"])[_to_numpy(target["labels"]) == class_idx]
        gt_by_image[image_idx] = {"boxes": boxes, "matched": np.zeros(len(boxes), dtype=bool)}
        num_gt += len(boxes)
    for image_idx, prediction in enumerate(predictions):
        mask = _to_numpy(prediction["labels"]) == class_idx
        for box, score in zip(_to_numpy(prediction["boxes"])[mask], _to_numpy(prediction["scores"])[mask]):
            detections.append((float(score), image_idx, box))
    detections.sort(key=lambda item: item[0], reverse=True)
    tp = np.zeros(len(detections), dtype=np.float32)
    fp = np.zeros(len(detections), dtype=np.float32)
    for idx, (_, image_idx, box) in enumerate(detections):
        gt = gt_by_image[image_idx]
        if len(gt["boxes"]) == 0:
            fp[idx] = 1
            continue
        ious = box_iou(box[None], gt["boxes"])[0]
        best_idx = int(np.argmax(ious))
        if ious[best_idx] >= iou_threshold and not gt["matched"][best_idx]:
            tp[idx] = 1
            gt["matched"][best_idx] = True
        else:
            fp[idx] = 1
    return tp, fp, num_gt


def box_iou(boxes1, boxes2):
    boxes1, boxes2 = _to_numpy(boxes1), _to_numpy(boxes2)
    lt = np.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = np.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = np.maximum(rb - lt, 0.0)
    intersection = wh[..., 0] * wh[..., 1]
    area1 = np.maximum(boxes1[:, 2:] - boxes1[:, :2], 0.0).prod(axis=1)
    area2 = np.maximum(boxes2[:, 2:] - boxes2[:, :2], 0.0).prod(axis=1)
    return intersection / np.maximum(area1[:, None] + area2[None] - intersection, 1e-9)


def voc_ap(recall, precision):
    recall = np.concatenate(([0.0], recall, [1.0]))
    precision = np.concatenate(([0.0], precision, [0.0]))
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    changes = np.flatnonzero(recall[1:] != recall[:-1])
    return float(((recall[changes + 1] - recall[changes]) * precision[changes + 1]).sum())


def plot_dataset_samples(dataset, class_names, num_samples=8, cols=4, seed=42):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    indices = random.Random(seed).sample(range(len(dataset)), k=min(num_samples, len(dataset)))
    rows = math.ceil(len(indices) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    axes = np.array(axes, dtype=object).reshape(-1).tolist()
    for ax, idx in zip(axes, indices):
        image, target = dataset[idx]
        image_np = _to_numpy(image)
        height, width = image_np.shape[:2]
        ax.imshow(image_np)
        ax.axis("off")
        ax.set_title(Path(target["image_path"]).name, fontsize=8)
        for box, label in zip(_to_numpy(target["boxes"]), _to_numpy(target["labels"])):
            x1, y1, x2, y2 = box * np.array((width, height, width, height))
            ax.add_patch(Rectangle(
                (x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="lime", linewidth=2,
            ))
            name = class_names[int(label)] if int(label) < len(class_names) else str(int(label))
            ax.text(x1, y1, name, color="black", fontsize=8, backgroundcolor="lime")
    for ax in axes[len(indices):]:
        ax.axis("off")
    fig.tight_layout()
    plt.show()


def _to_numpy(value):
    return value.numpy() if tf.is_tensor(value) else np.asarray(value)
