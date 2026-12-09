"""Native PyTorch Grad-CAM implementation for XAI-Guard.

This module implements Gradient-weighted Class Activation Mapping (Grad-CAM)
using only native PyTorch primitives (forward hooks and torch.autograd.grad).
No external Grad-CAM library is used for the core attribution computation.

The ResNet50-SupCon encoder replaces its final fully-connected layer with an
Identity, so a forward hook on ``model.encoder.layer4[-1]`` captures the last
convolutional feature map (shape ``(B, 2048, 7, 7)`` for a 224x224 input)
while the full forward pass still runs through average pooling and the
classification head to produce logits.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from xai_guard.config import DEVICE, THRESHOLD, TTA_ROTATIONS


class GradCAM:
    """Gradient-weighted Class Activation Mapping.

    Parameters
    ----------
    model:
        A loaded :class:`xai_guard.model.ResNet50Classifier` instance. The
        model is set to evaluation mode and its parameters are frozen.
    target_layer:
        The module to capture activations from. Defaults to
        ``model.encoder.layer4[-1]`` (the last ResNet50 bottleneck block).
    device:
        Torch device to run attribution on. Defaults to
        :data:`xai_guard.config.DEVICE`.
    """

    def __init__(self, model, target_layer=None, device=None):

        self.model = model
        self.model.eval()

        # Keep model parameters frozen; attribution only requires input grads.
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

        self.device = device if device is not None else DEVICE
        self.target_layer = (
            target_layer if target_layer is not None else self.model.encoder.layer4[-1]
        )

        self.activations = None
        self._hooks = []

    # ------------------------------------------------------------------
    # Hook management
    # ------------------------------------------------------------------
    def _forward_hook(self, module, module_input, module_output):

        # Keep the tensor attached to the computation graph so that
        # torch.autograd.grad can back-propagate to it.
        self.activations = module_output

    def _register_hook(self):

        hook = self.target_layer.register_forward_hook(self._forward_hook)
        self._hooks.append(hook)

    def _remove_hooks(self):

        for hook in self._hooks:
            hook.remove()

        self._hooks = []
        self.activations = None

    # ------------------------------------------------------------------
    # Core attribution (single orientation, non-normalized)
    # ------------------------------------------------------------------
    def _raw_cam(self, input_tensor, target_class):

        """Return a ReLU'd, upsampled, *non-normalized* CAM of shape (1, 1, H, W).

        The returned tensor is detached so that no computational graph is
        retained between successive explanations.
        """

        torch.set_grad_enabled(True)

        # Detached clone with gradients enabled on the input. The model
        # parameters themselves remain frozen (requires_grad=False).
        x = (
            input_tensor.detach()
            .clone()
            .to(self.device)
            .requires_grad_(True)
        )

        self._register_hook()

        try:

            logits = self.model(x)

            # Probability of the target class (class index, not argmax).
            probs = torch.softmax(logits.float(), dim=1)
            target_prob = probs[0, target_class]

            # Gradients of the target-class probability w.r.t. the captured
            # feature activations.
            grads = torch.autograd.grad(
                target_prob,
                self.activations,
                retain_graph=False,
                create_graph=False,
            )[0]

            # Channel importance weights: spatial global average pooling of
            # the gradients.
            weights = grads.mean(dim=(2, 3), keepdim=True)

            # Weighted sum of feature maps, then ReLU.
            cam = (weights * self.activations).sum(dim=1, keepdim=True)
            cam = F.relu(cam)

            # Upsample to the input resolution using bilinear interpolation.
            cam = F.interpolate(
                cam,
                size=input_tensor.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

            return cam.detach()

        finally:

            # Always remove hooks, including on exceptions, and release the
            # captured activations so no graph is retained.
            self._remove_hooks()
            torch.set_grad_enabled(False)

    # ------------------------------------------------------------------
    # Normalisation
    # ------------------------------------------------------------------
    @staticmethod
    def _normalize(cam):

        """Normalise a CAM to [0, 1]. Constant / zero maps stay zero."""

        cam = cam - cam.min()
        denominator = cam.max()

        if denominator.item() > 0:
            cam = cam / denominator
        else:
            cam = torch.zeros_like(cam)

        return cam.detach()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    @staticmethod
    def _target_class_from_probability(probability_all):

        """Map an ALL-probability to a target class index using the threshold.

        Uses the classification threshold (0.75), *not* argmax:
        probability_all >= threshold  -> target class ALL (1)
        otherwise                      -> target class HEM (0)
        """

        return 1 if probability_all >= THRESHOLD else 0

    def attribute(self, input_tensor, target_class=None):

        """Compute a normalised Grad-CAM heatmap for a single orientation.

        Parameters
        ----------
        input_tensor:
            Tensor of shape ``(1, 3, H, W)`` on any device.
        target_class:
            Target class index (0 = HEM, 1 = ALL). If ``None``, the target
            class is derived from the single-forward ALL probability using
            the classification threshold (not argmax).

        Returns
        -------
        torch.Tensor
            Normalised heatmap of shape ``(1, 1, H, W)`` in ``[0, 1]``.
        """

        input_tensor = input_tensor.to(self.device)

        if target_class is None:

            with torch.no_grad():
                logits = self.model(input_tensor)
                probs = torch.softmax(logits.float(), dim=1)

            target_class = self._target_class_from_probability(
                probs[0, 1].item()
            )

        raw_cam = self._raw_cam(input_tensor, target_class)
        return self._normalize(raw_cam)

    def attribute_tta(
        self,
        input_tensor,
        target_class=None,
        rotations=TTA_ROTATIONS,
    ):

        """TTA-aware Grad-CAM.

        For each rotation ``k`` in ``rotations``:

        1. Rotate the input by ``k`` (``torch.rot90``).
        2. Compute a *non-normalised* Grad-CAM map for ``target_class``.
        3. Rotate the heatmap back by the inverse rotation.

        The aligned heatmaps are then averaged and normalised *once* at the
        end. This aggregates orientation-specific Grad-CAM maps rather than
        producing an exact attribution decomposition of the averaged TTA
        probability.

        Parameters
        ----------
        input_tensor:
            Tensor of shape ``(1, 3, H, W)`` on any device.
        target_class:
            Target class index (0 = HEM, 1 = ALL). If ``None``, the target
            class is derived from the FP32 TTA ALL probability using the
            classification threshold (not argmax).
        rotations:
            Sequence of rotation counts (0, 1, 2, 3).

        Returns
        -------
        torch.Tensor
            Normalised aggregated heatmap of shape ``(1, 1, H, W)`` in
            ``[0, 1]``.
        """

        input_tensor = input_tensor.to(self.device)

        # Determine the target class from the FP32 TTA probability
        # (no autocast, not argmax).
        if target_class is None:

            probs_list = []
            for k in rotations:

                rotated = torch.rot90(input_tensor, k=k, dims=(-2, -1))

                with torch.no_grad():
                    logits = self.model(rotated)
                    probs = torch.softmax(logits.float(), dim=1)

                probs_list.append(probs)

            tta_probs = torch.stack(probs_list).mean(dim=0)
            target_class = self._target_class_from_probability(
                tta_probs[0, 1].item()
            )

        # Collect non-normalised, rotation-aligned heatmaps.
        heatmaps = []
        for k in rotations:

            rotated = torch.rot90(input_tensor, k=k, dims=(-2, -1))

            raw_cam = self._raw_cam(rotated, target_class)

            # Inverse rotation: rot90(x, k) is undone by rot90(x, -k).
            aligned = torch.rot90(raw_cam, k=-k, dims=(-2, -1))

            heatmaps.append(aligned)

        # Average the aligned, non-normalised heatmaps.
        aggregated = torch.stack(heatmaps).mean(dim=0)

        # Normalise the aggregated heatmap once at the end.
        return self._normalize(aggregated)

    def attribute_tta_diagnostic(
        self,
        input_tensor,
        target_class=None,
        rotations=TTA_ROTATIONS,
    ):

        """Diagnostic TTA-aware Grad-CAM returning intermediate maps.

        Identical to :meth:`attribute_tta` in attribution behaviour, but also
        returns the per-rotation heatmaps (before and after inverse rotation)
        so that a notebook can visualise the rotation/alignment steps. Does not
        modify the existing :meth:`attribute_tta` behaviour.

        Returns
        -------
        dict
            ``aggregated`` (normalised), ``aligned`` (list of aligned,
            non-normalised heatmaps), ``raw`` (list of non-normalised heatmaps
            on rotated inputs), ``rotated_inputs`` (list of rotated inputs),
            ``target_class`` (int).
        """

        input_tensor = input_tensor.to(self.device)

        if target_class is None:

            probs_list = []
            for k in rotations:

                rotated = torch.rot90(input_tensor, k=k, dims=(-2, -1))

                with torch.no_grad():
                    logits = self.model(rotated)
                    probs = torch.softmax(logits.float(), dim=1)

                probs_list.append(probs)

            tta_probs = torch.stack(probs_list).mean(dim=0)
            target_class = self._target_class_from_probability(
                tta_probs[0, 1].item()
            )

        rotated_inputs = []
        raw_heatmaps = []
        aligned_heatmaps = []

        for k in rotations:

            rotated = torch.rot90(input_tensor, k=k, dims=(-2, -1))
            rotated_inputs.append(rotated.detach().cpu())

            raw_cam = self._raw_cam(rotated, target_class)
            raw_heatmaps.append(raw_cam.detach().cpu())

            aligned = torch.rot90(raw_cam, k=-k, dims=(-2, -1))
            aligned_heatmaps.append(aligned.detach().cpu())

        aggregated = torch.stack(aligned_heatmaps).mean(dim=0)
        aggregated_normalized = self._normalize(aggregated)

        return {
            "aggregated": aggregated_normalized.detach().cpu(),
            "aligned": [h.detach().cpu() for h in aligned_heatmaps],
            "raw": [h.detach().cpu() for h in raw_heatmaps],
            "rotated_inputs": rotated_inputs,
            "target_class": target_class,
        }
