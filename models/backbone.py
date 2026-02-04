import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    """Basic residual block for ResNet12"""
    def __init__(self, in_channels, out_channels, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, 
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.conv3 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Shortcut connection
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, 
                         stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
    
    def forward(self, x):
        identity = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        
        out = self.conv3(out)
        out = self.bn3(out)
        
        out += self.shortcut(identity)
        out = self.relu(out)
        out = self.maxpool(out)
        
        return out


class ResNet12(nn.Module):
    """ResNet12 backbone as described in the paper"""
    def __init__(self, input_channels=3):
        super(ResNet12, self).__init__()
        
        # Four residual blocks
        self.layer1 = BasicBlock(input_channels, 64)
        self.layer2 = BasicBlock(64, 128)
        self.layer3 = BasicBlock(128, 256)
        self.layer4 = BasicBlock(256, 640)  # Output: 640 channels
        
    def forward(self, x):
        """
        Args:
            x: Input image tensor [B, 3, 84, 84]
        Returns:
            Feature map [B, 640, 5, 5]
        """
        x = self.layer1(x)  # [B, 64, 42, 42]
        x = self.layer2(x)  # [B, 128, 21, 21]
        x = self.layer3(x)  # [B, 256, 10, 10]
        x = self.layer4(x)  # [B, 640, 5, 5]
        
        return x


if __name__ == "__main__":
    # Test the backbone
    model = ResNet12()
    x = torch.randn(4, 3, 84, 84)
    out = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Expected: [4, 640, 5, 5]")