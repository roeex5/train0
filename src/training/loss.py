"""
Loss functions for computer use agent training.

Implements hybrid loss combining action classification and coordinate regression.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional
import json


class ComputerUseAgentLoss(nn.Module):
    """
    Hybrid loss for computer use agent training.

    Combines:
    - Language modeling loss (from Qwen2.5-VL)
    - Action type classification loss (optional, if parsing outputs)
    - Coordinate regression loss (optional, if parsing outputs)
    """

    def __init__(
        self,
        lambda_lm: float = 1.0,
        lambda_action: float = 0.5,
        lambda_coords: float = 1.0,
        parse_outputs: bool = False
    ):
        """
        Initialize loss function.

        Args:
            lambda_lm: Weight for language modeling loss
            lambda_action: Weight for action classification loss
            lambda_coords: Weight for coordinate regression loss
            parse_outputs: Whether to parse outputs for additional losses
        """
        super().__init__()

        self.lambda_lm = lambda_lm
        self.lambda_action = lambda_action
        self.lambda_coords = lambda_coords
        self.parse_outputs = parse_outputs

        # Loss functions
        self.action_criterion = nn.CrossEntropyLoss()
        self.coord_criterion = nn.L1Loss()  # MAE for coordinates

    def forward(
        self,
        model_outputs: Dict[str, torch.Tensor],
        targets: Optional[List[str]] = None,
        metadata: Optional[List[Dict]] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Compute loss.

        Args:
            model_outputs: Dictionary from model forward pass
            targets: List of target JSON strings
            metadata: List of metadata dictionaries

        Returns:
            Dictionary with:
                - loss: Total loss
                - lm_loss: Language modeling loss
                - action_loss: Action classification loss (if parse_outputs)
                - coord_loss: Coordinate regression loss (if parse_outputs)
        """
        losses = {}

        # Language modeling loss (from Qwen2.5-VL)
        if "loss" in model_outputs:
            lm_loss = model_outputs["loss"]
            losses["lm_loss"] = lm_loss
            total_loss = self.lambda_lm * lm_loss
        else:
            total_loss = torch.tensor(0.0, device=model_outputs["logits"].device)

        # Additional losses if parsing outputs
        if self.parse_outputs and targets is not None:
            # Parse targets
            parsed_targets = [json.loads(t) for t in targets]

            # TODO: Parse model outputs and compute additional losses
            # This would require decoding the model's generated text
            # and extracting action types and coordinates

            # For now, we rely on the language modeling loss
            pass

        losses["loss"] = total_loss

        return losses


class ActionTypeLoss(nn.Module):
    """
    Action type classification loss.

    Used when we have direct action type predictions.
    """

    def __init__(self, num_classes: int = 5):
        """
        Initialize action type loss.

        Args:
            num_classes: Number of action types
        """
        super().__init__()
        self.criterion = nn.CrossEntropyLoss()

    def forward(
        self,
        action_logits: torch.Tensor,
        target_actions: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute action classification loss.

        Args:
            action_logits: [batch_size, num_classes]
            target_actions: [batch_size] with class indices

        Returns:
            Classification loss
        """
        return self.criterion(action_logits, target_actions)


class CoordinateLoss(nn.Module):
    """
    Coordinate regression loss for mouse actions.

    Uses L1 loss (MAE) for robustness to outliers.
    """

    def __init__(self, reduction: str = "mean"):
        """
        Initialize coordinate loss.

        Args:
            reduction: Reduction method ('mean', 'sum', 'none')
        """
        super().__init__()
        self.reduction = reduction

    def forward(
        self,
        pred_coords: torch.Tensor,
        target_coords: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute coordinate regression loss.

        Args:
            pred_coords: [batch_size, 2] predicted (x, y) in [0, 1]
            target_coords: [batch_size, 2] target (x, y) in [0, 1]
            mask: [batch_size] binary mask (1 for mouse actions, 0 otherwise)

        Returns:
            L1 loss (MAE)
        """
        # L1 loss
        loss = F.l1_loss(pred_coords, target_coords, reduction='none')  # [batch_size, 2]

        # Average over coordinates
        loss = loss.mean(dim=1)  # [batch_size]

        # Apply mask if provided
        if mask is not None:
            loss = loss * mask
            if self.reduction == 'mean':
                # Average only over valid samples
                return loss.sum() / (mask.sum() + 1e-8)
            elif self.reduction == 'sum':
                return loss.sum()
            else:
                return loss
        else:
            if self.reduction == 'mean':
                return loss.mean()
            elif self.reduction == 'sum':
                return loss.sum()
            else:
                return loss


class IoULoss(nn.Module):
    """
    IoU-based loss for coordinate prediction.

    Treats predicted and target coordinates as small bounding boxes
    and maximizes their IoU.

    This is more advanced and can be used for better coordinate accuracy.
    """

    def __init__(self, box_size: float = 0.05):
        """
        Initialize IoU loss.

        Args:
            box_size: Size of box around point (as fraction of image size)
        """
        super().__init__()
        self.box_size = box_size

    def forward(
        self,
        pred_coords: torch.Tensor,
        target_coords: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute IoU loss.

        Args:
            pred_coords: [batch_size, 2] predicted (x, y) in [0, 1]
            target_coords: [batch_size, 2] target (x, y) in [0, 1]
            mask: [batch_size] binary mask

        Returns:
            1 - IoU loss (to minimize)
        """
        # Create boxes around points
        half_size = self.box_size / 2

        # Predicted boxes
        pred_x1 = pred_coords[:, 0] - half_size
        pred_y1 = pred_coords[:, 1] - half_size
        pred_x2 = pred_coords[:, 0] + half_size
        pred_y2 = pred_coords[:, 1] + half_size

        # Target boxes
        target_x1 = target_coords[:, 0] - half_size
        target_y1 = target_coords[:, 1] - half_size
        target_x2 = target_coords[:, 0] + half_size
        target_y2 = target_coords[:, 1] + half_size

        # Intersection
        inter_x1 = torch.max(pred_x1, target_x1)
        inter_y1 = torch.max(pred_y1, target_y1)
        inter_x2 = torch.min(pred_x2, target_x2)
        inter_y2 = torch.min(pred_y2, target_y2)

        inter_area = torch.clamp(inter_x2 - inter_x1, min=0) * torch.clamp(inter_y2 - inter_y1, min=0)

        # Union
        pred_area = (pred_x2 - pred_x1) * (pred_y2 - pred_y1)
        target_area = (target_x2 - target_x1) * (target_y2 - target_y1)
        union_area = pred_area + target_area - inter_area

        # IoU
        iou = inter_area / (union_area + 1e-8)

        # Loss is 1 - IoU
        loss = 1 - iou

        # Apply mask
        if mask is not None:
            loss = loss * mask
            return loss.sum() / (mask.sum() + 1e-8)
        else:
            return loss.mean()


def compute_metrics(
    predictions: List[Dict],
    targets: List[str]
) -> Dict[str, float]:
    """
    Compute evaluation metrics.

    Args:
        predictions: List of prediction dictionaries
        targets: List of target JSON strings

    Returns:
        Dictionary with metrics
    """
    parsed_targets = [json.loads(t) for t in targets]

    # Action type accuracy
    correct_actions = 0
    total_actions = len(predictions)

    # Coordinate errors (for mouse actions)
    coord_errors = []

    for pred, target in zip(predictions, parsed_targets):
        # Action type accuracy
        if pred.get("action_type") == target.get("action_type"):
            correct_actions += 1

        # Coordinate error (if both are mouse actions)
        if (pred.get("action_type") in ["MOUSE_CLICK", "MOUSE_DOUBLE_CLICK"] and
            target.get("action_type") in ["MOUSE_CLICK", "MOUSE_DOUBLE_CLICK"]):

            pred_params = pred.get("parameters", {})
            target_params = target.get("parameters", {})

            if "x" in pred_params and "x" in target_params:
                pred_x = pred_params["x"]
                pred_y = pred_params["y"]
                target_x = target_params["x"]
                target_y = target_params["y"]

                # L2 distance (normalized coords)
                error = ((pred_x - target_x) ** 2 + (pred_y - target_y) ** 2) ** 0.5
                coord_errors.append(error)

    metrics = {
        "action_accuracy": correct_actions / total_actions if total_actions > 0 else 0.0,
        "coord_mae": sum(coord_errors) / len(coord_errors) if coord_errors else 0.0,
    }

    return metrics
