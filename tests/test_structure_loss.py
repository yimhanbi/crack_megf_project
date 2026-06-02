import torch
import torch.nn as nn

from losses.segmentation_loss import SegmentationLoss
from losses.boundary_loss import BoundaryLoss
from losses.cldice_loss import CLDiceLoss


class SegStructureLoss(nn.Module):
    """
    Segmentation + Structure Preservation Supervision.

    L_seg = BCE(Ŷ, Y) + DiceLoss(Ŷ, Y)

    L_struct = L_boundary + lambda_topo * L_topo

    L_total = L_seg + lambda_struct * L_struct
    """

    def __init__(
        self,
        lambda_struct: float = 1.0,
        lambda_topo: float = 0.5,
        boundary_kernel_size: int = 3,
        skeleton_iter: int = 10,
    ):
        super().__init__()

        self.lambda_struct = lambda_struct
        self.lambda_topo = lambda_topo

        self.seg_loss = SegmentationLoss()
        self.boundary_loss = BoundaryLoss(kernel_size=boundary_kernel_size)
        self.topo_loss = CLDiceLoss(num_iter=skeleton_iter)

    def forward(self, logits: torch.Tensor, target: torch.Tensor):
        """
        Args:
            logits: [B, 1, H, W], raw model output
            target: [B, 1, H, W], binary ground-truth mask

        Returns:
            total_loss
            loss_dict
        """

        target = target.float()

        # 1. Pixel / region supervision
        l_seg, seg_dict = self.seg_loss(logits, target)

        # Probability mask for boundary and topology losses
        pred = torch.sigmoid(logits)

        # 2. Boundary supervision
        l_boundary, boundary_dict = self.boundary_loss(pred, target)

        # 3. Topology supervision
        l_topo, topo_dict = self.topo_loss(pred, target)

        # 4. Structure preservation loss
        l_struct = l_boundary + self.lambda_topo * l_topo

        # 5. Final loss
        total_loss = l_seg + self.lambda_struct * l_struct

        loss_dict = {
            "loss_total": total_loss.detach(),
            "loss_seg": l_seg.detach(),
            "loss_boundary": l_boundary.detach(),
            "loss_topo": l_topo.detach(),
            "loss_struct": l_struct.detach(),
            "lambda_struct": torch.tensor(self.lambda_struct),
            "lambda_topo": torch.tensor(self.lambda_topo),
        }

        loss_dict.update(seg_dict)
        loss_dict.update(boundary_dict)
        loss_dict.update(topo_dict)

        return total_loss, loss_dict