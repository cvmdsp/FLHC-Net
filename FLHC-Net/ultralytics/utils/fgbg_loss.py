"""FGBG auxiliary losses for this repository's YOLOv8 detection criterion."""

import torch

from ultralytics.utils.loss import v8DetectionLoss


class v8FGBGDetectionLoss(v8DetectionLoss):
    """Keep box/cls/DFL logging and explicitly add auxiliary training losses.

    Validation uses the original three detection losses. The latest weighted,
    batch-mean auxiliary training losses are exposed as last_aux (detached).
    """

    def __init__(self, model):
        super().__init__(model)
        self.head = model.model[-1]
        self.fg_weight = float(model.yaml.get("fgbg_fg_weight", 0.25))
        self.bg_weight = float(model.yaml.get("fgbg_bg_weight", 0.25))
        self.last_aux = {}
        # The parent in this fork stores the entire model. It is unnecessary
        # here and would create model -> criterion -> model checkpoint cycles.
        del self.model

    def __call__(self, preds, batch):
        aux = None
        if (isinstance(preds, tuple) and len(preds) == 2
                and isinstance(preds[1], dict) and "fg_logits" in preds[1]):
            preds, aux = preds
        detection_loss, items = super().__call__(preds, batch)
        if aux is None:
            if self.head.training:
                raise ValueError("Missing FGBG auxiliary predictions during training")
            return detection_loss, items

        batch_size, _, height, width = batch["img"].shape
        device = aux["fg_logits"][0].device
        with torch.no_grad():
            # YOLO batch boxes: normalized xywh on the transformed input canvas.
            boxes = batch["bboxes"].to(device=device, dtype=torch.float32)
            indices = batch["batch_idx"].reshape(-1).to(device)
            center = boxes[:, :2] * boxes.new_tensor([width, height])
            half = boxes[:, 2:] * boxes.new_tensor([width, height]) / 2
            xyxy = torch.cat((center - half, center + half), dim=1)
            targets = [xyxy[indices == i] for i in range(batch_size)]
        losses = self.head.auxiliary_loss(
            aux, targets,
            fg_weight=self.fg_weight if self.head.use_fg_loss else 0.0,
            bg_weight=self.bg_weight if self.head.use_bg_loss else 0.0)
        self.last_aux = {name: value.detach() for name, value in losses.items()}
        # Match YOLOv8's existing loss.sum() * batch_size convention.
        return detection_loss + sum(losses.values()) * batch_size, items
