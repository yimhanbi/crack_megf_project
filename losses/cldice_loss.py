import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftSkeleton(nn.Module):
    """
    Differentiable soft skeletonization for thin-structure segmentation.
    clDice 논문 방식을 따른다.

    Erosion  = -MaxPool(-x)
    Dilation = MaxPool(x)
    Opening  = Dilation(Erosion(x))
    Component= ReLU(x - Opening(x))
    """

    def __init__(self, num_iter: int = 10):
        super().__init__()
        self.num_iter = num_iter

    def soft_erode(self, x: torch.Tensor) -> torch.Tensor:
        p1 = -F.max_pool2d(-x, kernel_size=(3, 1), stride=1, padding=(1, 0))
        p2 = -F.max_pool2d(-x, kernel_size=(1, 3), stride=1, padding=(0, 1))
        return torch.min(p1, p2)

    def soft_dilate(self, x: torch.Tensor) -> torch.Tensor:
        return F.max_pool2d(x, kernel_size=3, stride=1, padding=1)

    def soft_open(self, x: torch.Tensor) -> torch.Tensor:
        return self.soft_dilate(self.soft_erode(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        img = x
        opened   = self.soft_open(img)
        skeleton = F.relu(img - opened)

        for _ in range(self.num_iter):
            img    = self.soft_erode(img)
            opened = self.soft_open(img)
            delta  = F.relu(img - opened)
            skeleton = skeleton + F.relu(delta - skeleton * delta)

        skeleton = skeleton.clamp(0.0, 1.0)
        return skeleton


class CLDiceLoss(nn.Module):
    """
    L_topo = 1 - clDice(Ŷ, Y)

    T_prec = Σ(S_Ŷ · Y)  / (ΣS_Ŷ + ε)
    T_sens = Σ(S_Y · Ŷ)  / (ΣS_Y  + ε)
    clDice = 2 · T_prec · T_sens / (T_prec + T_sens + ε)
    """

    def __init__(self, num_iter: int = 10, eps: float = 1e-6):
        super().__init__()
        self.eps           = eps
        self.soft_skeleton = SoftSkeleton(num_iter=num_iter)

    def forward(self, pred: torch.Tensor, target: torch.Tensor):
        target = target.float()

        s_pred   = self.soft_skeleton(pred)
        s_target = self.soft_skeleton(target)

        t_prec = torch.sum(s_pred * target)  / (torch.sum(s_pred)   + self.eps)
        t_sens = torch.sum(s_target * pred)  / (torch.sum(s_target) + self.eps)

        cldice = (2.0 * t_prec * t_sens + self.eps) / (t_prec + t_sens + self.eps)
        loss   = 1.0 - cldice

        loss_dict = {
            "loss_topo": loss.detach(),
            "cldice":    cldice.detach(),
            "tprec":     t_prec.detach(),
            "tsens":     t_sens.detach(),
        }

        return loss, loss_dict
