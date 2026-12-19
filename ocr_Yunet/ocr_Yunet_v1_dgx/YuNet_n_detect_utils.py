import math
import random
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

if __package__:
    from .YuNet_n_detect import decode_yunet_boxes, flatten_yunet_outputs, make_grid_priors, normalize_image_size
else:
    from YuNet_n_detect import decode_yunet_boxes, flatten_yunet_outputs, make_grid_priors, normalize_image_size

try:
    from tqdm.auto import tqdm as _tqdm
except ImportError:
    _tqdm = None

try:
    from torchvision.ops import batched_nms as torchvision_batched_nms
except (ImportError, RuntimeError):
    torchvision_batched_nms = None


@dataclass(frozen=True)
class AssignResult:
    num_gts: int
    gt_inds: torch.Tensor
    max_overlaps: torch.Tensor
    labels: torch.Tensor


class SimOTAAssigner:
    def __init__(
        self,
        center_radius=2.5,
        candidate_topk=10,
        iou_weight=3.0,
        cls_weight=1.0,
    ):
        self.center_radius = center_radius
        self.candidate_topk = candidate_topk
        self.iou_weight = iou_weight
        self.cls_weight = cls_weight

    @torch.no_grad()
    def assign(
        self,
        pred_scores,
        priors,
        decoded_bboxes,
        gt_bboxes,
        gt_labels,
        eps=1e-7,
    ):
        inf = 100000.0
        num_gt = gt_bboxes.size(0)
        num_bboxes = decoded_bboxes.size(0)
        assigned_gt_inds = decoded_bboxes.new_full((num_bboxes,), 0, dtype=torch.long)

        valid_mask, is_in_boxes_and_center = self.get_in_gt_and_in_center_info(priors, gt_bboxes)
        valid_decoded_bbox = decoded_bboxes[valid_mask]
        valid_pred_scores = pred_scores[valid_mask]
        num_valid = valid_decoded_bbox.size(0)

        if num_gt == 0 or num_bboxes == 0 or num_valid == 0:
            max_overlaps = decoded_bboxes.new_zeros((num_bboxes,))
            assigned_labels = decoded_bboxes.new_full((num_bboxes,), -1, dtype=torch.long)
            return AssignResult(num_gt, assigned_gt_inds, max_overlaps, assigned_labels)

        pairwise_ious = bbox_overlaps(valid_decoded_bbox, gt_bboxes)
        iou_cost = -torch.log(pairwise_ious + eps)
        gt_onehot_label = (
            F.one_hot(gt_labels.to(torch.int64), pred_scores.shape[-1])
            .float()
            .unsqueeze(0)
            .repeat(num_valid, 1, 1)
        )
        valid_pred_scores = valid_pred_scores.unsqueeze(1).repeat(1, num_gt, 1)
        cls_cost = F.binary_cross_entropy(
            valid_pred_scores.to(dtype=torch.float32).sqrt(),
            gt_onehot_label,
            reduction="none",
        ).sum(-1).to(dtype=valid_pred_scores.dtype)

        cost_matrix = (
            cls_cost * self.cls_weight
            + iou_cost * self.iou_weight
            + (~is_in_boxes_and_center) * inf
        )
        matched_pred_ious, matched_gt_inds = self.dynamic_k_matching(
            cost_matrix,
            pairwise_ious,
            num_gt,
            valid_mask,
        )

        assigned_gt_inds[valid_mask] = matched_gt_inds + 1
        assigned_labels = assigned_gt_inds.new_full((num_bboxes,), -1)
        assigned_labels[valid_mask] = gt_labels[matched_gt_inds].long()
        max_overlaps = assigned_gt_inds.new_full((num_bboxes,), -inf, dtype=torch.float32)
        max_overlaps[valid_mask] = matched_pred_ious
        return AssignResult(num_gt, assigned_gt_inds, max_overlaps, assigned_labels)

    def get_in_gt_and_in_center_info(self, priors, gt_bboxes):
        num_gt = gt_bboxes.size(0)
        repeated_x = priors[:, 0].unsqueeze(1).repeat(1, num_gt)
        repeated_y = priors[:, 1].unsqueeze(1).repeat(1, num_gt)
        repeated_stride_x = priors[:, 2].unsqueeze(1).repeat(1, num_gt)
        repeated_stride_y = priors[:, 3].unsqueeze(1).repeat(1, num_gt)

        left = repeated_x - gt_bboxes[:, 0]
        top = repeated_y - gt_bboxes[:, 1]
        right = gt_bboxes[:, 2] - repeated_x
        bottom = gt_bboxes[:, 3] - repeated_y
        deltas = torch.stack((left, top, right, bottom), dim=1)
        is_in_gts = deltas.min(dim=1).values > 0
        is_in_gts_all = is_in_gts.sum(dim=1) > 0

        gt_cxs = (gt_bboxes[:, 0] + gt_bboxes[:, 2]) / 2.0
        gt_cys = (gt_bboxes[:, 1] + gt_bboxes[:, 3]) / 2.0
        ct_box_l = gt_cxs - self.center_radius * repeated_stride_x
        ct_box_t = gt_cys - self.center_radius * repeated_stride_y
        ct_box_r = gt_cxs + self.center_radius * repeated_stride_x
        ct_box_b = gt_cys + self.center_radius * repeated_stride_y

        center_left = repeated_x - ct_box_l
        center_top = repeated_y - ct_box_t
        center_right = ct_box_r - repeated_x
        center_bottom = ct_box_b - repeated_y
        center_deltas = torch.stack((center_left, center_top, center_right, center_bottom), dim=1)
        is_in_cts = center_deltas.min(dim=1).values > 0
        is_in_cts_all = is_in_cts.sum(dim=1) > 0

        valid_mask = is_in_gts_all | is_in_cts_all
        is_in_boxes_and_centers = is_in_gts[valid_mask, :] & is_in_cts[valid_mask, :]
        return valid_mask, is_in_boxes_and_centers

    def dynamic_k_matching(self, cost, pairwise_ious, num_gt, valid_mask):
        matching_matrix = torch.zeros_like(cost, dtype=torch.uint8)
        candidate_topk = min(self.candidate_topk, pairwise_ious.size(0))
        topk_ious, _ = torch.topk(pairwise_ious, candidate_topk, dim=0)
        dynamic_ks = torch.clamp(topk_ious.sum(0).int(), min=1)

        for gt_idx in range(num_gt):
            _, pos_idx = torch.topk(cost[:, gt_idx], k=dynamic_ks[gt_idx], largest=False)
            matching_matrix[:, gt_idx][pos_idx] = 1

        prior_match_gt_mask = matching_matrix.sum(1) > 1
        if prior_match_gt_mask.sum() > 0:
            _, cost_argmin = torch.min(cost[prior_match_gt_mask, :], dim=1)
            matching_matrix[prior_match_gt_mask, :] *= 0
            matching_matrix[prior_match_gt_mask, cost_argmin] = 1

        fg_mask_inboxes = matching_matrix.sum(1) > 0
        valid_mask[valid_mask.clone()] = fg_mask_inboxes
        matched_gt_inds = matching_matrix[fg_mask_inboxes, :].argmax(1)
        matched_pred_ious = (matching_matrix * pairwise_ious).sum(1)[fg_mask_inboxes]
        return matched_pred_ious, matched_gt_inds


def eiou_loss(pred, target, smooth_point=0.1, eps=1e-7, reduction="none"):
    px1, py1, px2, py2 = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
    tx1, ty1, tx2, ty2 = target[:, 0], target[:, 1], target[:, 2], target[:, 3]

    ex1 = torch.min(px1, tx1)
    ey1 = torch.min(py1, ty1)
    ix1 = torch.max(px1, tx1)
    iy1 = torch.max(py1, ty1)
    ix2 = torch.min(px2, tx2)
    iy2 = torch.min(py2, ty2)
    xmin = torch.min(ix1, ix2)
    ymin = torch.min(iy1, iy2)
    xmax = torch.max(ix1, ix2)
    ymax = torch.max(iy1, iy2)

    intersection = (
        (ix2 - ex1) * (iy2 - ey1)
        + (xmin - ex1) * (ymin - ey1)
        - (ix1 - ex1) * (ymax - ey1)
        - (xmax - ex1) * (iy1 - ey1)
    )
    union = (px2 - px1) * (py2 - py1) + (tx2 - tx1) * (ty2 - ty1) - intersection + eps
    ious = 1 - intersection / union
    smooth_sign = (ious < smooth_point).detach().float()
    loss = 0.5 * smooth_sign * ious.pow(2) / smooth_point + (1 - smooth_sign) * (
        ious - 0.5 * smooth_point
    )

    if reduction == "none":
        return loss
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    raise ValueError(f"Unsupported reduction: {reduction}")


def bbox_overlaps(bboxes1, bboxes2, eps=1e-6):
    if bboxes1.numel() == 0 or bboxes2.numel() == 0:
        return bboxes1.new_zeros((bboxes1.size(0), bboxes2.size(0)))

    lt = torch.max(bboxes1[:, None, :2], bboxes2[:, :2])
    rb = torch.min(bboxes1[:, None, 2:], bboxes2[:, 2:])
    wh = (rb - lt).clamp(min=0)
    overlap = wh[:, :, 0] * wh[:, :, 1]
    area1 = (bboxes1[:, 2] - bboxes1[:, 0]) * (bboxes1[:, 3] - bboxes1[:, 1])
    area2 = (bboxes2[:, 2] - bboxes2[:, 0]) * (bboxes2[:, 3] - bboxes2[:, 1])
    union = area1[:, None] + area2 - overlap
    return overlap / (union + eps)


class YuNetYoloCriterion(nn.Module):
    def __init__(
        self,
        num_classes,
        img_size=None,
        strides=(8, 16, 32),
        box_weight=5.0,
        cls_weight=1.0,
        obj_weight=1.0,
        assigner=None,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.image_size = normalize_image_size(img_size) if img_size is not None else None
        self.strides = tuple(strides)
        self.box_weight = box_weight
        self.cls_weight = cls_weight
        self.obj_weight = obj_weight
        self.assigner = assigner or SimOTAAssigner(center_radius=2.5)

    def forward(self, outputs, targets):
        cls_scores, bbox_preds, objectnesses = outputs
        batch_size = cls_scores[0].shape[0]
        feature_shapes = [score.shape[-2:] for score in cls_scores]
        flat_cls, flat_bbox, flat_obj = flatten_yunet_outputs(outputs)
        priors = make_grid_priors(
            feature_shapes,
            self.strides,
            device=flat_bbox.device,
            dtype=flat_bbox.dtype,
        )
        decoded_boxes = decode_yunet_boxes(flat_bbox, priors)
        expanded_priors = priors.unsqueeze(0).repeat(batch_size, 1, 1)

        assigned_targets = [
            self._get_target_single(
                cls_pred=flat_cls[idx].detach(),
                objectness=flat_obj[idx].squeeze(-1).detach(),
                priors=expanded_priors[idx],
                decoded_boxes=decoded_boxes[idx].detach(),
                target=targets[idx],
                default_image_size=self._infer_image_size(feature_shapes),
            )
            for idx in range(batch_size)
        ]

        pos_masks = torch.cat([target["pos_mask"] for target in assigned_targets], dim=0)
        cls_targets = torch.cat([target["cls_target"] for target in assigned_targets], dim=0)
        obj_targets = torch.cat([target["obj_target"] for target in assigned_targets], dim=0)
        obj_valid_masks = torch.cat(
            [target["obj_valid_mask"] for target in assigned_targets], dim=0
        )
        bbox_targets = torch.cat([target["bbox_target"] for target in assigned_targets], dim=0)
        num_pos = sum(target["num_pos"] for target in assigned_targets)
        num_total_samples = max(float(num_pos), 1.0)

        flat_cls_all = flat_cls.reshape(-1, self.num_classes)
        flat_obj_all = flat_obj.reshape(-1, 1)
        decoded_boxes_all = decoded_boxes.reshape(-1, 4)

        loss_obj = (
            F.binary_cross_entropy_with_logits(
                flat_obj_all[obj_valid_masks],
                obj_targets[obj_valid_masks],
                reduction="sum",
            )
            / num_total_samples
            * self.obj_weight
        )

        if pos_masks.any():
            loss_cls = (
                F.binary_cross_entropy_with_logits(
                    flat_cls_all[pos_masks],
                    cls_targets,
                    reduction="sum",
                )
                / num_total_samples
                * self.cls_weight
            )
            loss_bbox = (
                eiou_loss(
                    decoded_boxes_all[pos_masks],
                    bbox_targets,
                    reduction="sum",
                )
                / num_total_samples
                * self.box_weight
            )
        else:
            zero = flat_cls_all.sum() * 0
            loss_cls = zero
            loss_bbox = zero

        loss = loss_obj + loss_cls + loss_bbox
        return {
            "loss": loss,
            "loss_obj": loss_obj.detach(),
            "loss_cls": loss_cls.detach(),
            "loss_bbox": loss_bbox.detach(),
        }

    @torch.no_grad()
    def _get_target_single(
        self,
        cls_pred,
        objectness,
        priors,
        decoded_boxes,
        target,
        default_image_size,
    ):
        device = cls_pred.device
        dtype = cls_pred.dtype
        num_priors = priors.shape[0]
        boxes = self._target_boxes_to_pixels(target, default_image_size, device, dtype)
        ignore_boxes = self._target_boxes_to_pixels(
            target,
            default_image_size,
            device,
            dtype,
            key="ignore_boxes",
        )
        obj_valid_mask = self._objectness_valid_mask(priors, ignore_boxes)
        labels = target["labels"].to(device=device, dtype=torch.long)
        valid = (labels >= 0) & (labels < self.num_classes)
        boxes = boxes[valid]
        labels = labels[valid]

        if labels.numel() == 0:
            return {
                "pos_mask": cls_pred.new_zeros(num_priors).bool(),
                "cls_target": cls_pred.new_zeros((0, self.num_classes)),
                "obj_target": cls_pred.new_zeros((num_priors, 1)),
                "obj_valid_mask": obj_valid_mask,
                "bbox_target": cls_pred.new_zeros((0, 4)),
                "num_pos": 0,
            }

        offset_priors = torch.cat((priors[:, :2] + priors[:, 2:] * 0.5, priors[:, 2:]), dim=-1)
        assign_result = self.assigner.assign(
            cls_pred.sigmoid() * objectness.unsqueeze(1).sigmoid(),
            offset_priors,
            decoded_boxes,
            boxes,
            labels,
        )

        pos_mask = assign_result.gt_inds > 0
        pos_indices = torch.nonzero(pos_mask, as_tuple=False).squeeze(1)
        assigned_gt_indices = assign_result.gt_inds[pos_indices] - 1
        num_pos = pos_indices.numel()

        if num_pos == 0:
            return {
                "pos_mask": pos_mask,
                "cls_target": cls_pred.new_zeros((0, self.num_classes)),
                "obj_target": cls_pred.new_zeros((num_priors, 1)),
                "obj_valid_mask": obj_valid_mask,
                "bbox_target": cls_pred.new_zeros((0, 4)),
                "num_pos": 0,
            }

        pos_labels = labels[assigned_gt_indices]
        pos_ious = assign_result.max_overlaps[pos_indices].to(dtype=dtype)
        cls_target = F.one_hot(pos_labels, self.num_classes).to(dtype) * pos_ious.unsqueeze(-1)
        obj_target = cls_pred.new_zeros((num_priors, 1))
        obj_target[pos_indices] = 1
        obj_valid_mask[pos_indices] = True
        bbox_target = boxes[assigned_gt_indices]

        return {
            "pos_mask": pos_mask,
            "cls_target": cls_target,
            "obj_target": obj_target,
            "obj_valid_mask": obj_valid_mask,
            "bbox_target": bbox_target,
            "num_pos": num_pos,
        }

    def _target_boxes_to_pixels(
        self,
        target,
        default_image_size,
        device,
        dtype,
        key="boxes",
    ):
        boxes = target.get(key)
        if boxes is None:
            return torch.zeros((0, 4), device=device, dtype=dtype)
        boxes = boxes.to(device=device, dtype=dtype)
        if boxes.numel() == 0:
            return boxes.reshape(0, 4)

        width, height = self._target_image_size(target, default_image_size)
        scale = boxes.new_tensor((width, height, width, height))
        return boxes * scale

    @staticmethod
    def _objectness_valid_mask(priors, ignore_boxes):
        if ignore_boxes.numel() == 0:
            return torch.ones(priors.shape[0], device=priors.device, dtype=torch.bool)
        centers = priors[:, :2] + priors[:, 2:] * 0.5
        inside = (
            (centers[:, None, 0] >= ignore_boxes[None, :, 0])
            & (centers[:, None, 0] <= ignore_boxes[None, :, 2])
            & (centers[:, None, 1] >= ignore_boxes[None, :, 1])
            & (centers[:, None, 1] <= ignore_boxes[None, :, 3])
        )
        return ~inside.any(dim=1)

    def _target_image_size(self, target, default_image_size):
        image_size = target.get("image_size", self.image_size or default_image_size)
        return normalize_image_size(image_size)

    def _infer_image_size(self, feature_shapes):
        height, width = feature_shapes[0]
        return int(width * self.strides[0]), int(height * self.strides[0])


def batched_nms(boxes, scores, labels, iou_threshold):
    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.long, device=boxes.device)

    if torchvision_batched_nms is not None:
        return torchvision_batched_nms(boxes, scores, labels, iou_threshold)

    keep = []
    for label in torch.unique(labels):
        label_indices = torch.nonzero(labels == label, as_tuple=False).squeeze(1)
        label_keep = nms(boxes[label_indices], scores[label_indices], iou_threshold)
        keep.append(label_indices[label_keep])

    keep = torch.cat(keep, dim=0)
    return keep[scores[keep].argsort(descending=True)]


def nms(boxes, scores, iou_threshold):
    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.long, device=boxes.device)

    x1, y1, x2, y2 = boxes.unbind(dim=1)
    areas = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    order = scores.argsort(descending=True)
    keep = []

    while order.numel() > 0:
        idx = order[0]
        keep.append(idx)
        if order.numel() == 1:
            break

        rest = order[1:]
        xx1 = torch.maximum(x1[idx], x1[rest])
        yy1 = torch.maximum(y1[idx], y1[rest])
        xx2 = torch.minimum(x2[idx], x2[rest])
        yy2 = torch.minimum(y2[idx], y2[rest])
        inter = (xx2 - xx1).clamp(min=0) * (yy2 - yy1).clamp(min=0)
        union = areas[idx] + areas[rest] - inter
        iou = inter / union.clamp(min=torch.finfo(boxes.dtype).eps)
        order = rest[iou <= iou_threshold]

    return torch.stack(keep)


@torch.no_grad()
def postprocess_yunet_outputs(
    outputs,
    img_size=None,
    strides=(8, 16, 32),
    score_threshold=0.05,
    nms_iou_threshold=0.45,
    max_detections=100,
    pre_nms_topk=1000,
):
    cls_scores, bbox_preds, objectnesses = outputs
    feature_shapes = [score.shape[-2:] for score in cls_scores]
    flat_cls, flat_bbox, flat_obj = flatten_yunet_outputs(outputs)
    priors = make_grid_priors(
        feature_shapes,
        strides,
        device=flat_bbox.device,
        dtype=flat_bbox.dtype,
    )

    image_size = normalize_image_size(img_size) if img_size is not None else infer_image_size(feature_shapes, strides)
    boxes = clamp_boxes(decode_yunet_boxes(flat_bbox, priors), image_size)
    class_scores = flat_cls.sigmoid()
    object_scores = flat_obj.squeeze(-1).sigmoid()

    results = []
    for batch_idx in range(boxes.shape[0]):
        scores, labels = class_scores[batch_idx].max(dim=1)
        scores = scores * object_scores[batch_idx]
        keep = scores >= score_threshold

        image_boxes = boxes[batch_idx][keep]
        image_scores = scores[keep]
        image_labels = labels[keep]

        if pre_nms_topk > 0 and image_scores.numel() > pre_nms_topk:
            image_scores, topk_indices = image_scores.topk(pre_nms_topk)
            image_boxes = image_boxes[topk_indices]
            image_labels = image_labels[topk_indices]

        keep_indices = batched_nms(
            image_boxes,
            image_scores,
            image_labels,
            nms_iou_threshold,
        )
        if max_detections > 0:
            keep_indices = keep_indices[:max_detections]

        results.append(
            {
                "boxes": image_boxes[keep_indices].detach().cpu(),
                "scores": image_scores[keep_indices].detach().cpu(),
                "labels": image_labels[keep_indices].detach().cpu(),
            }
        )

    return results


@torch.no_grad()
def export_widerperson_predictions(
    model,
    loader,
    device,
    output_dir,
    img_size=None,
    score_threshold=0.001,
    nms_iou_threshold=0.45,
    max_detections=1000,
    pre_nms_topk=5000,
):
    model.eval()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_width, model_height = normalize_image_size(img_size)

    for images, targets in loader:
        outputs = model(images.to(device, non_blocking=True))
        detections = postprocess_yunet_outputs(
            outputs,
            img_size=img_size,
            score_threshold=score_threshold,
            nms_iou_threshold=nms_iou_threshold,
            max_detections=max_detections,
            pre_nms_topk=pre_nms_topk,
        )

        for detection, target in zip(detections, targets):
            original_width, original_height = target["original_size"]
            scale = detection["boxes"].new_tensor(
                (
                    original_width / model_width,
                    original_height / model_height,
                    original_width / model_width,
                    original_height / model_height,
                )
            )
            boxes = detection["boxes"] * scale
            scores = detection["scores"]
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
        image_size = normalize_image_size(img_size) if img_size is not None else normalize_image_size(target["image_size"])
        scale = target["boxes"].new_tensor((image_size[0], image_size[1], image_size[0], image_size[1]))
        boxes = (target["boxes"] * scale).detach().cpu().float()
        labels = target["labels"].detach().cpu().long()
        metric_targets.append({"boxes": boxes, "labels": labels})
    return metric_targets


@torch.no_grad()
def evaluate_detection_map(
    model,
    loader,
    device,
    img_size=None,
    score_threshold=0.05,
    nms_iou_threshold=0.45,
    max_detections=100,
    pre_nms_topk=1000,
    max_batches=None,
    desc=None,
):
    predictions, targets = collect_detection_results(
        model,
        loader,
        device,
        img_size=img_size,
        score_threshold=score_threshold,
        nms_iou_threshold=nms_iou_threshold,
        max_detections=max_detections,
        pre_nms_topk=pre_nms_topk,
        max_batches=max_batches,
        desc=desc,
    )
    return compute_map(predictions, targets, max_detections=max_detections)


@torch.no_grad()
def collect_detection_results(
    model,
    loader,
    device,
    img_size=None,
    score_threshold=0.05,
    nms_iou_threshold=0.45,
    max_detections=100,
    pre_nms_topk=1000,
    max_batches=None,
    desc=None,
):
    model.eval()
    predictions = []
    targets = []

    iterable = loader
    pbar = None
    if desc is not None and _tqdm is not None:
        total = max_batches if max_batches is not None else len(loader)
        pbar = _tqdm(
            loader,
            desc=desc,
            total=total,
            leave=True,
        )
        iterable = pbar

    for batch_idx, (images, batch_targets) in enumerate(iterable):
        if max_batches is not None and batch_idx >= max_batches:
            break

        images = images.to(device, non_blocking=True)
        outputs = model(images)
        predictions.extend(
            postprocess_yunet_outputs(
                outputs,
                img_size=img_size,
                score_threshold=score_threshold,
                nms_iou_threshold=nms_iou_threshold,
                max_detections=max_detections,
                pre_nms_topk=pre_nms_topk,
            )
        )
        targets.extend(targets_to_metric_format(batch_targets, img_size))

    if pbar is not None:
        pbar.close()

    return predictions, targets


@torch.no_grad()
def evaluate_detection_report(
    model,
    loader,
    device,
    class_names,
    img_size=None,
    score_threshold=0.05,
    nms_iou_threshold=0.45,
    max_detections=100,
    pre_nms_topk=1000,
    report_iou_threshold=0.50,
):
    predictions, targets = collect_detection_results(
        model,
        loader,
        device,
        img_size=img_size,
        score_threshold=score_threshold,
        nms_iou_threshold=nms_iou_threshold,
        max_detections=max_detections,
        pre_nms_topk=pre_nms_topk,
    )
    metrics = compute_map(
        predictions,
        targets,
        max_detections=max_detections,
        class_metrics=True,
    )
    report = detection_classification_report(
        predictions,
        targets,
        class_names,
        iou_threshold=report_iou_threshold,
    )
    classes = metrics.get("classes")
    map_per_class = metrics.get("map_per_class")
    mar_per_class = metrics.get("mar_100_per_class")
    if all(torch.is_tensor(value) for value in (classes, map_per_class, mar_per_class)):
        for class_id, class_map, class_mar in zip(classes, map_per_class, mar_per_class):
            row = report[int(class_id)]
            row["coco_map_50_95"] = float(class_map)
            row["coco_mar_100"] = float(class_mar)
    return metrics, report


def detection_classification_report(
    predictions,
    targets,
    class_names,
    iou_threshold=0.50,
):
    iou_thresholds = [round(0.50 + 0.05 * idx, 2) for idx in range(10)]
    report = []

    for class_idx, class_name in enumerate(class_names):
        tp, fp, support = detection_outcomes_for_class(
            predictions,
            targets,
            class_idx,
            iou_threshold,
        )
        true_positives = int(tp.sum().item())
        false_positives = int(fp.sum().item())
        false_negatives = support - true_positives
        precision = true_positives / max(true_positives + false_positives, 1)
        recall = true_positives / max(support, 1)
        f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
        aps = [
            average_precision_for_class(predictions, targets, class_idx, threshold)
            for threshold in iou_thresholds
        ]
        report.append(
            {
                "class_id": class_idx,
                "class_name": class_name,
                "support": support,
                "predictions": true_positives + false_positives,
                "true_positives": true_positives,
                "false_positives": false_positives,
                "false_negatives": false_negatives,
                "precision": precision,
                "recall": recall,
                "f1_score": f1,
                "ap50": aps[0],
                "ap75": aps[5],
                "map_50_95": sum(aps) / len(aps),
                "coco_map_50_95": None,
                "coco_mar_100": None,
            }
        )

    return report


def summarize_detection_report(report):
    supported = [row for row in report if row["support"] > 0]
    total_support = sum(row["support"] for row in report)
    total_predictions = sum(row["predictions"] for row in report)
    true_positives = sum(row["true_positives"] for row in report)
    false_positives = sum(row["false_positives"] for row in report)
    false_negatives = sum(row["false_negatives"] for row in report)
    micro_precision = true_positives / max(true_positives + false_positives, 1)
    micro_recall = true_positives / max(true_positives + false_negatives, 1)
    micro_f1 = 2.0 * micro_precision * micro_recall / max(
        micro_precision + micro_recall,
        1e-12,
    )

    summary = {
        "classes_with_support": len(supported),
        "support": total_support,
        "predictions": total_predictions,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "micro_precision": micro_precision,
        "micro_recall": micro_recall,
        "micro_f1_score": micro_f1,
    }
    for metric in ("precision", "recall", "f1_score", "ap50", "ap75", "map_50_95"):
        summary[f"macro_{metric}"] = sum(row[metric] for row in supported) / max(
            len(supported),
            1,
        )
        summary[f"weighted_{metric}"] = sum(
            row[metric] * row["support"] for row in supported
        ) / max(total_support, 1)

    return summary


def infer_image_size(feature_shapes, strides):
    height, width = feature_shapes[0]
    return int(width * strides[0]), int(height * strides[0])


def clamp_boxes(boxes, image_size):
    width, height = image_size
    boxes = boxes.clone()
    boxes[..., 0::2] = boxes[..., 0::2].clamp(0, width)
    boxes[..., 1::2] = boxes[..., 1::2].clamp(0, height)
    return boxes


def compute_map(predictions, targets, max_detections=100, class_metrics=False):
    try:
        from torchmetrics.detection.mean_ap import MeanAveragePrecision
    except (ImportError, ModuleNotFoundError):
        return compute_map_fallback(predictions, targets)

    try:
        metric = MeanAveragePrecision(
            box_format="xyxy",
            iou_type="bbox",
            max_detection_thresholds=[1, 10, max_detections],
            class_metrics=class_metrics,
        )
    except TypeError:
        metric = MeanAveragePrecision(
            box_format="xyxy",
            iou_type="bbox",
            class_metrics=class_metrics,
        )

    try:
        metric.update(predictions, targets)
        values = metric.compute()
    except (ImportError, ModuleNotFoundError):
        return compute_map_fallback(predictions, targets)

    result = {key: _metric_value(value) for key, value in values.items()}
    if float(result.get("map", 0.0)) < 0 and "map_50" in result:
        result["map"] = _mean_valid_precision(values)
    return result


def _mean_valid_precision(values):
    precision = values.get("precision")
    if not torch.is_tensor(precision):
        return 0.0
    valid = precision[precision >= 0]
    if valid.numel() == 0:
        return 0.0
    return float(valid.mean().detach().cpu())


def compute_map_fallback(predictions, targets):
    labels = sorted(
        {
            int(label)
            for target in targets
            for label in target["labels"].tolist()
        }
    )
    if not labels:
        return {"map": 0.0, "map_50": 0.0, "map_75": 0.0}

    iou_thresholds = [round(0.5 + 0.05 * idx, 2) for idx in range(10)]
    aps_by_threshold = []
    for threshold in iou_thresholds:
        aps = [
            average_precision_for_class(predictions, targets, label, threshold)
            for label in labels
        ]
        aps_by_threshold.append(float(sum(aps) / max(len(aps), 1)))

    return {
        "map": float(sum(aps_by_threshold) / len(aps_by_threshold)),
        "map_50": aps_by_threshold[0],
        "map_75": aps_by_threshold[5],
    }


def average_precision_for_class(predictions, targets, class_idx, iou_threshold):
    tp, fp, num_gt = detection_outcomes_for_class(
        predictions,
        targets,
        class_idx,
        iou_threshold,
    )
    if num_gt == 0 or tp.numel() == 0:
        return 0.0

    precision = torch.cumsum(tp, dim=0) / torch.clamp(torch.cumsum(tp + fp, dim=0), min=1e-9)
    recall = torch.cumsum(tp, dim=0) / num_gt
    return voc_ap(recall, precision)


def detection_outcomes_for_class(predictions, targets, class_idx, iou_threshold):
    gt_by_image = {}
    num_gt = 0
    detections = []

    for image_idx, target in enumerate(targets):
        mask = target["labels"] == class_idx
        boxes = target["boxes"][mask]
        gt_by_image[image_idx] = {"boxes": boxes, "matched": torch.zeros(len(boxes), dtype=torch.bool)}
        num_gt += len(boxes)

    for image_idx, prediction in enumerate(predictions):
        mask = prediction["labels"] == class_idx
        for box, score in zip(prediction["boxes"][mask], prediction["scores"][mask]):
            detections.append((float(score), image_idx, box))

    if not detections:
        empty = torch.zeros(0, dtype=torch.float32)
        return empty, empty.clone(), num_gt

    detections.sort(key=lambda item: item[0], reverse=True)
    tp = torch.zeros(len(detections), dtype=torch.float32)
    fp = torch.zeros(len(detections), dtype=torch.float32)

    for idx, (_, image_idx, box) in enumerate(detections):
        gt = gt_by_image[image_idx]
        gt_boxes = gt["boxes"]
        if gt_boxes.numel() == 0:
            fp[idx] = 1
            continue

        ious = box_iou(box.unsqueeze(0), gt_boxes).squeeze(0)
        best_iou, best_idx = ious.max(dim=0)
        if best_iou >= iou_threshold and not gt["matched"][best_idx]:
            tp[idx] = 1
            gt["matched"][best_idx] = True
        else:
            fp[idx] = 1

    return tp, fp, num_gt


def box_iou(boxes1, boxes2):
    if boxes1.numel() == 0 or boxes2.numel() == 0:
        return boxes1.new_zeros((boxes1.shape[0], boxes2.shape[0]))

    lt = torch.maximum(boxes1[:, None, :2], boxes2[:, :2])
    rb = torch.minimum(boxes1[:, None, 2:], boxes2[:, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]

    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0)
    return inter / (area1[:, None] + area2 - inter).clamp(min=1e-9)


def voc_ap(recall, precision):
    recall = torch.cat((torch.tensor([0.0]), recall, torch.tensor([1.0])))
    precision = torch.cat((torch.tensor([0.0]), precision, torch.tensor([0.0])))

    for idx in range(precision.numel() - 1, 0, -1):
        precision[idx - 1] = torch.maximum(precision[idx - 1], precision[idx])

    changes = torch.nonzero(recall[1:] != recall[:-1], as_tuple=False).squeeze(1)
    return float(((recall[changes + 1] - recall[changes]) * precision[changes + 1]).sum())


def plot_dataset_samples(dataset, class_names, num_samples=8, cols=4, seed=42):
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Rectangle

    rng = random.Random(seed)
    indices = rng.sample(range(len(dataset)), k=min(num_samples, len(dataset)))
    rows = math.ceil(len(indices) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    axes = np.array(axes, dtype=object).reshape(-1).tolist()

    for ax, idx in zip(axes, indices):
        image, target = dataset[idx]
        image_np = image.permute(1, 2, 0).numpy()
        height, width = image_np.shape[:2]
        ax.imshow(image_np)
        ax.axis("off")
        ax.set_title(str(target["image_path"]).split("/")[-1], fontsize=8)

        for box, label in zip(target["boxes"], target["labels"]):
            x1, y1, x2, y2 = box.tolist()
            x1 *= width
            x2 *= width
            y1 *= height
            y2 *= height
            ax.add_patch(
                Rectangle(
                    (x1, y1),
                    x2 - x1,
                    y2 - y1,
                    fill=False,
                    edgecolor="lime",
                    linewidth=2,
                )
            )
            name = class_names[int(label)] if int(label) < len(class_names) else str(int(label))
            ax.text(x1, y1, name, color="black", fontsize=8, backgroundcolor="lime")

    for ax in axes[len(indices):]:
        ax.axis("off")

    plt.tight_layout()
    plt.show()


def _metric_value(value):
    if torch.is_tensor(value):
        if value.numel() == 1:
            return float(value.detach().cpu())
        return value.detach().cpu()
    return value
