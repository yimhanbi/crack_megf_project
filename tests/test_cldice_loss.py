import torch

from losses.cldice_loss import SoftSkeleton, CLDiceLoss


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    skeletonizer = SoftSkeleton(num_iter=10).to(device)
    criterion = CLDiceLoss(num_iter=10).to(device)

    # dummy prediction probability mask
    pred = torch.rand(2, 1, 256, 256, device=device, requires_grad=True)

    # sparse crack-like target
    target = (torch.rand(2, 1, 256, 256, device=device) > 0.97).float()

    s_pred = skeletonizer(pred)
    s_target = skeletonizer(target)

    print("pred shape:", pred.shape)
    print("target shape:", target.shape)
    print("s_pred shape:", s_pred.shape)
    print("s_target shape:", s_target.shape)
    print("s_pred range:", s_pred.min().item(), s_pred.max().item())

    loss, loss_dict = criterion(pred, target)

    print("loss:", loss.item())
    print({k: v.item() for k, v in loss_dict.items()})

    loss.backward()
    print("backward ok")


if __name__ == "__main__":
    main()