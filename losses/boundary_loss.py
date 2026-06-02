import torch
import torch.nn as nn
import torch.nn.functional as F

from losses.segmentation_loss import DiceLoss

class BoundaryLoss(nn.Module):
    """Morphological Boundary extraction"""
    
    def __init__(self,kernel_size: int = 3):
        super().__init__()
        
        #홀수 커널만 허용
        assert kernel_size % 2 == 1, "Kernel size 홀수여야 함"
        
        self.kernel_size = kernel_size
        
        #padding = kernel_size
        self.padding = kernel_size // 2
        
    def forward(self, mask: torch.Tensor) -> torch.Tensor:
        """
        Args: 
        x: (B, 1, H, W), 0-1 범위의 probability 또는 binary mask
        
        Returns:
        boundary : (B, 1, H, W), 경계 맵 (0~1 clamp)
        """
        
        # Dilation: X ⊕ k_b = MaxPool(X)
        dilated = F.max_pool2d(
            x,
            kernel_size=self.kernel_size,
            stride=1,
            padding=self.padding,
        )
        
        #Erosion:  X ⊕ k_b = MaxPool(X)
        eroded = -F.max_pool2d(
            -x,
            kernel_size=self.kernel_size,
            stride=1,
            padding=self.padding,
        )
        
        #Boundary map B(x) = dilated - eroded
        boundary = dilated - eroded
        
        #수치 오차 방지를 위해 0~1 clamp
        boundary = boundary.clamp(0.0,1,0)
        
        return boundary
    
    
class BoundaryLoss(nn.Moudle):
    """Boundary Loss 
    L_boundary = BCE(B_Ŷ, B_Y) + DiceLoss(B_Ŷ, B_Y)
    """
    
    def __init__(
        self,
        kernel_size: int = 3,
        bce_weight: float = 1.0,
        dice_weight: float = 1.0,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.extractor = BoundaryExtractor(kernel_size=kernel_size)
        self.dice_loss = DiceLoss(eps=eps)
        
        
        def forward(
            self,
            pred: torch.Tensor,
            target: torch.Tensor,
        ) -> tuple[torch.Tensor, dict]:
            """
            Args:
                pred: (B, 1, H, W) - 모델의 raw 력값 (sigmoid 적용 전)
                target: (B, 1, H, W) - binary GT mask (0 또는 1)
                
            Returns:
                scalar Boundary Loss (배치 평균)와 로그 딕셔너리
            """
            target = target.float()
            
            # 1) Boundary map 추출
            b_pred = self.extractor(pred)
            b_target = self.extractor(target)
            
            # 2) BCE 
            b_pred_clamped = b_pred.clamp(1e-6,1.0,1e-6)
            bce = F.binary_cross_entropy(b_pred_clamped, b_target)
            
            
            # 3) Dice 
            dice = self.dice_loss(b_pred, b_target)
            
            #4) 최종 loss
            loss = self.bce_weight * bce + self.dice_weight * dice
            
            loss_dict = {
                "loss_boundary": loss.detach(),
                "loss_boundary_bce": bce.detach(),
                "loss_boundary_dice": dice.detach(),
            }
            
            return total_loss, log_dict