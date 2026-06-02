import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """
    Binary Dice Loss.

    Dice = (2 * |P ∩ G| + eps) / (|P| + |G| + eps)
    Loss = 1 - Dice

    Args:
        eps (float): 분모 0 방지용 smoothing 상수. 기본값 1e-6.
    """

    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred   : [B, 1, H, W], sigmoid 적용된 확률값 (0~1)
            target : [B, 1, H, W], binary GT mask (0 or 1)

        Returns:
            scalar Dice loss (배치 평균)
        """
        pred   = pred.float()
        target = target.float()

        # 공간 차원(C, H, W) 전체를 합산해 샘플별 스칼라로 만듦
        dims = (1, 2, 3)

        intersection = torch.sum(pred * target, dim=dims)
        denominator  = torch.sum(pred, dim=dims) + torch.sum(target, dim=dims)

        # eps를 분자·분모 모두에 적용: all-zero 샘플에서도 안정적
        dice = (2.0 * intersection + self.eps) / (denominator + self.eps)

        return 1.0 - dice.mean()


class SegmentationLoss(nn.Module):
    """
    Binary Segmentation Loss.

    L_seg = w_bce * BCE(logits, Y) + w_dice * DiceLoss(sigmoid(logits), Y)

    BCE 는 logits 를 직접 받아 수치 안정성을 확보하고,
    Dice 는 sigmoid 확률값을 받아 픽셀 overlap 을 측정한다.

    Args:
        bce_weight  (float): BCE  항 가중치. 기본값 1.0.
        dice_weight (float): Dice 항 가중치. 기본값 1.0.
        eps         (float): DiceLoss 내부 smoothing 상수. 기본값 1e-6.
    """

    def __init__(
        self,
        bce_weight:  float = 1.0,
        dice_weight: float = 1.0,
        eps:         float = 1e-6,
    ):
        super().__init__()
        self.bce_weight  = bce_weight
        self.dice_weight = dice_weight
        self.dice_loss   = DiceLoss(eps=eps)

    def forward(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
    ) -> tuple[torch.Tensor, dict]:
        """
        Args:
            logits : [B, 1, H, W], 모델 raw output (sigmoid 적용 전)
            target : [B, 1, H, W], binary GT mask (0 or 1)

        Returns:
            loss      : scalar, 가중 합산된 최종 loss
            loss_dict : 각 항목별 detach 된 loss 값 (logging 용)
        """
        target = target.float()

        # BCE: logits 직접 사용 → 내부에서 log-sum-exp trick 으로 수치 안정
        bce = F.binary_cross_entropy_with_logits(logits, target)

        # Dice: sigmoid 확률값 사용
        pred = torch.sigmoid(logits)
        dice = self.dice_loss(pred, target)

        # 최종 loss = 가중 합
        loss = self.bce_weight * bce + self.dice_weight * dice

        # logging 용 dict (detach 로 gradient 그래프 분리)
        loss_dict = {
            "loss_seg":  loss.detach(),   # 최종 합산 loss
            "loss_bce":  bce.detach(),    # BCE 항 (raw, 가중치 미적용)
            "loss_dice": dice.detach(),   # Dice 항 (raw, 가중치 미적용)
        }

        return loss, loss_dict
