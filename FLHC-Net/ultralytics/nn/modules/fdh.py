"""FDH with Gaussian foreground supervision and bounded background subtraction."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules.block import DFL
from ultralytics.utils.tal import dist2bbox, make_anchors


class Conv_GN(nn.Module):
    """Convolution + GroupNorm + SiLU; supports arbitrary channel counts."""

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        super().__init__()
        if p is None:
            p = d * (k - 1) // 2
        self.conv = nn.Conv2d(c1, c2, k, s, p, groups=g,
                              dilation=d, bias=False)
        self.gn = nn.GroupNorm(math.gcd(16, c2), c2)
        self.act = (nn.SiLU() if act is True else
                    act if isinstance(act, nn.Module) else nn.Identity())

    def forward(self, x):
        return self.act(self.gn(self.conv(x)))


class Scale(nn.Module):
    def __init__(self, scale=1.0):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(float(scale)))

    def forward(self, x):
        return x * self.scale


class FDH(nn.Module):
    """Shared LSCD head with explicitly returned auxiliary predictions.

    Default forward outputs match the supplied Detect_LSCD.
    Training with return_aux=True returns (detection_outputs, auxiliary_maps).
    gt_bboxes used by auxiliary_loss must be post-augmentation pixel xyxy
    boxes, one tensor of shape (Ni, 4) per image, including empty tensors.
    """

    dynamic = False
    export = False
    format = ""

    def __init__(self, nc=80, hidc=256, fg_strength=0.25,
                 bg_strength=1.0, bg_limit=2.0, fg_prior=0.01,
                 use_fg_gate=True, use_bg_subtract=True,
                 use_fg_loss=True, use_bg_loss=True, ch=()):
        super().__init__()
        if not ch or nc < 1 or hidc < 1:
            raise ValueError("ch must be nonempty; nc and hidc must be positive")
        if not 0 < fg_prior < 1:
            raise ValueError("fg_prior must be in (0, 1)")
        if not 0 <= fg_strength <= 1 or bg_strength < 0 or bg_limit <= 0:
            raise ValueError("Invalid foreground/background correction strengths")
        self.nc, self.nl, self.reg_max = nc, len(ch), 16
        self.no = nc + 4 * self.reg_max
        # Ultralytics computes and assigns stride during model construction.
        self.stride = torch.zeros(self.nl)
        self.shape = None
        self.anchors = torch.empty(0)
        self.strides = torch.empty(0)
        self.fg_strength = float(fg_strength)
        self.bg_strength = float(bg_strength)
        self.bg_limit = float(bg_limit)
        self.fg_prior = float(fg_prior)
        self.use_fg_gate = bool(use_fg_gate)
        self.use_bg_subtract = bool(use_bg_subtract)
        self.use_fg_loss = bool(use_fg_loss)
        self.use_bg_loss = bool(use_bg_loss)
        self.return_aux = False

        self.conv = nn.ModuleList(Conv_GN(c, hidc, 1) for c in ch)
        self.share_conv = nn.Sequential(Conv_GN(hidc, hidc, 3),
                                        Conv_GN(hidc, hidc, 3))
        self.cv2 = nn.Conv2d(hidc, 4 * self.reg_max, 1)
        self.cv3 = nn.Conv2d(hidc, nc, 1)
        self.scale = nn.ModuleList(Scale(1.0) for _ in ch)
        self.dfl = DFL(self.reg_max)

        # Shared across levels, preserving LSCD's parameter sharing.
        self.fg_pred = nn.Conv2d(hidc, 1, 3, padding=1)
        self.bg_pred = nn.Conv2d(hidc + 1, 1, 3, padding=1)
        self.reset_aux_parameters()

    def __setstate__(self, state):
        """Restore pre-ablation checkpoints with their original full FGBG behavior.

        torch.load restores module attributes without calling __init__. Only
        missing flags receive defaults; saved ablation flags stay unchanged.
        """
        super().__setstate__(state)
        for name in ("use_fg_gate", "use_bg_subtract", "use_fg_loss", "use_bg_loss"):
            if not hasattr(self, name):
                setattr(self, name, True)

    def reset_aux_parameters(self):
        # Initially gate == 1 and background correction == 0.
        nn.init.zeros_(self.fg_pred.weight)
        nn.init.constant_(self.fg_pred.bias,
                          math.log(self.fg_prior / (1 - self.fg_prior)))
        nn.init.zeros_(self.bg_pred.weight)
        nn.init.zeros_(self.bg_pred.bias)

    def forward(self, x, return_aux=None):
        if return_aux is None:
            return_aux = self.return_aux
        if len(x) != self.nl:
            raise ValueError(f"Expected {self.nl} feature levels, got {len(x)}")
        outputs, fg_logits, bg_maps = [], [], []
        for i, feature in enumerate(x):
            feature = self.share_conv(self.conv[i](feature))
            # Regression receives the original shared feature.
            box = self.scale[i](self.cv2(feature))
            fg_logit = self.fg_pred(feature)
            foreground = fg_logit.sigmoid()
            gate = (1 + self.fg_strength * (foreground - self.fg_prior)
                    if self.use_fg_gate else 1.0)
            background = self.bg_limit * torch.tanh(
                self.bg_pred(torch.cat((feature, foreground), dim=1)))
            cls = self.cv3(feature * gate)
            if self.use_bg_subtract:
                cls = cls - self.bg_strength * background
            outputs.append(torch.cat((box, cls), dim=1))
            if self.training and return_aux:
                fg_logits.append(fg_logit)
                bg_maps.append(background)

        if self.training:
            if return_aux:
                return outputs, dict(fg_logits=fg_logits, bg_maps=bg_maps)
            return outputs
        if return_aux:
            raise ValueError("return_aux=True is supported only during training")

        # Include every level's size, device and dtype in the grid cache key.
        key = (tuple(tuple(t.shape) for t in outputs), outputs[0].device,
               outputs[0].dtype, tuple(self.stride.tolist()))
        if self.dynamic or self.shape != key:
            self.anchors, self.strides = (
                t.transpose(0, 1) for t in
                make_anchors(outputs, self.stride, 0.5))
            self.shape = key
        shape = outputs[0].shape
        merged = torch.cat([t.view(shape[0], self.no, -1)
                            for t in outputs], dim=2)
        if self.export and self.format in (
                "saved_model", "pb", "tflite", "edgetpu", "tfjs"):
            box, cls = merged[:, :4 * self.reg_max], merged[:, 4 * self.reg_max:]
        else:
            box, cls = merged.split((4 * self.reg_max, self.nc), dim=1)
        if self.export and self.format in ("tflite", "edgetpu"):
            image_size = box.new_tensor(
                [shape[3], shape[2], shape[3], shape[2]]).reshape(1, 4, 1)
            norm = self.strides / (self.stride[0] * image_size)
            decoded = dist2bbox(self.dfl(box) * norm,
                               self.anchors.unsqueeze(0) * norm[:, :2],
                               xywh=True, dim=1)
        else:
            decoded = self.decode_bboxes(box)
        prediction = torch.cat((decoded, cls.sigmoid()), dim=1)
        return prediction if self.export else (prediction, outputs)

    def decode_bboxes(self, bboxes):
        return dist2bbox(self.dfl(bboxes), self.anchors.unsqueeze(0),
                         xywh=True, dim=1) * self.strides

    def bias_init(self):
        nn.init.constant_(self.cv2.bias, 1.0)
        nn.init.constant_(self.cv3.bias,
                          math.log(5 / self.nc / (640 / 16) ** 2))
        self.reset_aux_parameters()

    @torch.no_grad()
    def _gaussian_targets(self, reference, gt_bboxes, stride,
                          image_shapes=None):
        """Max-compose GT Gaussians on cell centers; no GT in inference.

        Every level supervises all ships. This does not implement EIT or
        assign ships to levels; the original detector retains that task.
        """
        batch, _, height, width = reference.shape
        target = reference.new_zeros((batch, 1, height, width), dtype=torch.float32)
        valid = torch.ones_like(target)
        yy, xx = torch.meshgrid(
            torch.arange(height, device=reference.device, dtype=torch.float32) + 0.5,
            torch.arange(width, device=reference.device, dtype=torch.float32) + 0.5,
            indexing="ij")
        for b, boxes in enumerate(gt_bboxes):
            boxes = torch.as_tensor(boxes, device=reference.device,
                                    dtype=torch.float32).reshape(-1, 4)
            if image_shapes is not None:
                image_h, image_w = image_shapes[b][:2]
                valid[b, 0] = ((yy * stride < image_h) &
                               (xx * stride < image_w)).float()
            for box in boxes:
                if not torch.isfinite(box).all() or (box[2:] <= box[:2]).any():
                    continue
                center = (box[:2] + box[2:]) / (2 * stride)
                # Paper-inspired sigma = half the box size in feature units.
                # A 0.75-cell minimum keeps tiny targets visible on coarse maps.
                sigma = ((box[2:] - box[:2]) / (2 * stride)).clamp(min=0.75)
                distance = ((xx - center[0]) / sigma[0]).square() + \
                           ((yy - center[1]) / sigma[1]).square()
                gaussian = torch.exp(-0.5 * distance)
                gaussian = gaussian * (distance <= 9).float()
                target[b, 0] = torch.maximum(target[b, 0], gaussian)
        return target, valid

    @staticmethod
    def _balanced_mean(error, target, valid):
        # Balance object neighborhoods against the much larger sea background.
        foreground = (target > 0.05).float() * valid
        background = (target <= 0.05).float() * valid
        fg_count, bg_count = foreground.sum(), background.sum()
        fg_loss = (error * foreground).sum() / fg_count.clamp_min(1)
        bg_loss = (error * background).sum() / bg_count.clamp_min(1)
        groups = (fg_count > 0).float() + (bg_count > 0).float()
        return (fg_loss + bg_loss) / groups.clamp_min(1)

    def auxiliary_loss(self, aux, gt_bboxes, image_shapes=None,
                       fg_weight=0.25, bg_weight=0.25):
        """Return weighted scalar auxiliary losses; add to detector loss.

        image_shapes: optional per-image valid (height, width) BEFORE right/
        bottom padding, in the same pixel coordinate system as gt_bboxes.
        Do not pass original image sizes for letterboxed/resized boxes.
        """
        fg_maps, bg_maps = aux["fg_logits"], aux["bg_maps"]
        if len(fg_maps) != self.nl or len(bg_maps) != self.nl:
            raise ValueError("Auxiliary predictions must cover every feature level")
        if len(gt_bboxes) != fg_maps[0].shape[0]:
            raise ValueError("Supply one xyxy box tensor for every batch image")
        if image_shapes is not None and len(image_shapes) != len(gt_bboxes):
            raise ValueError("image_shapes and gt_bboxes must have equal lengths")
        if not torch.isfinite(self.stride).all() or (self.stride <= 0).any():
            raise ValueError("Set actual detection strides before computing loss")
        loss_fg, loss_bg = [], []
        for i, (fg, bg) in enumerate(zip(fg_maps, bg_maps)):
            target, valid = self._gaussian_targets(
                fg, gt_bboxes, float(self.stride[i]), image_shapes)
            # Explicit FP32 protects auxiliary losses under autocast.
            with torch.autocast(device_type=fg.device.type, enabled=False):
                fg_error = F.binary_cross_entropy_with_logits(
                    fg.float(), target, reduction="none")
                # Positive background, negative foreground, bounded magnitude.
                bg_target = self.bg_limit * (1 - 2 * target)
                bg_error = F.smooth_l1_loss(
                    bg.float(), bg_target, reduction="none")
                loss_fg.append(self._balanced_mean(fg_error, target, valid))
                loss_bg.append(self._balanced_mean(bg_error, target, valid))
        return {"loss_fg": fg_weight * torch.stack(loss_fg).mean(),
                "loss_bg": bg_weight * torch.stack(loss_bg).mean()}
