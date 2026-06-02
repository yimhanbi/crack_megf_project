import torch
import torch.nn as nn
import torch.nn.functional as F

class PatchTokenEncoder(nn.Module):
    """
    CNN 기반 patch feature extractor 
    """
    
    def __init__(self, in_channels: int = 3, embed_dim: int = 128):
        super().__init__()
        
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, embed_dim //2, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(embed_dim //2),
            nn.GELU(),
            
            #H/2, W/2 -> H/4, W/4
            nn.Conv2d(embed_dim //2, embed_dim, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(embed_dim),
            nn.GELU(),
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
        x: (B, C_in, H, W)
        
        Returns:
        tokens: (B, embed_dim, H/4, W/4)
        """
        
        return self.encoder(x)
    
class INPStyleEnvExtractor(nn.Module):
    """
    INP 논문 방식의 style feature extractor
    """
    
    def __init__(
        self,
        embed_dim: int = 128,
        num_heads: int = 128,
        num_env_classes: int = 4,
    ): 
        super().__init__()
        
        #Global Average Pooling 후 flatten -> (B, embed_dim)
        self.gap = nn.AdaptiveAvgPool2d(1)
        
        #q_env: environment query vector
        self.q_proj= nn.Sequential(
            nn.Linear(embed_dim, env_dim),
            nn.GELU(),
            nn.Linear(env_dim, env_dim),
        )
        
        #Z_env: global environment vector
        self.z_proj = nn.Sequential(
            nn.Linear(embed_dim, env_dim),
            nn.GELU(),
            nn.Linear(env_dim, env_dim),
        )
        