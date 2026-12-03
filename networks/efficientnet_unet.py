
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

class ConvBlock(nn.Module):
    def __init__(self, in_c, out_c, drop_prob=0.1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=drop_prob) 
        )
    def forward(self, x):
        return self.conv(x)

class EfficientNetUNet(nn.Module):
    def __init__(self, num_classes=2, pretrained=True):
        super(EfficientNetUNet, self).__init__()
        
        # 1. Encoder (EfficientNet-B0)
        if pretrained:
            weights = EfficientNet_B0_Weights.DEFAULT
        else:
            weights = None
            
        self.backbone = efficientnet_b0(weights=weights)
        
        # Modify first layer for 1-channel input
        # Original: Conv2d(3, 32, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1), bias=False)
        original_layer = self.backbone.features[0][0]
        new_layer = nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1, bias=False)
        
        if pretrained:
            with torch.no_grad():
                # Sum weights: [32, 3, 3, 3] -> [32, 1, 3, 3]
                new_layer.weight.data = original_layer.weight.data.sum(dim=1, keepdim=True)
                
        self.backbone.features[0][0] = new_layer
        
        # Extract features
        # efficientnet_b0.features structure:
        # 0: Conv3x3 (s2) -> /2, 32ch
        # 1: MBConv1 (s1) -> /2, 16ch  -> Take x1
        # 2: MBConv6 (s2) -> /4, 24ch  -> Take x2
        # 3: MBConv6 (s2) -> /8, 40ch  -> Take x3
        # 4: MBConv6 (s1) -> /8, 80ch
        # 5: MBConv6 (s1) -> /8, 112ch -> Take x4 (Wait, Layer 4 is s2? No, check specific config)
        # 6: MBConv6 (s2) -> /16, 192ch
        # 7: MBConv6 (s1) -> /16, 320ch -> Take x5 (Wait, typical B0 is /32 at end)
        
        # Let's double check B0 strides:
        # L0: s2 (/2)
        # L1: s1 (/2)
        # L2: s2 (/4)
        # L3: s2 (/8)
        # L4: s1 (/8)?? Usually B0 goes deep? 
        # Standard: 
        #   Start /2
        #   Block 1: /2
        #   Block 2: /4 (Stride 2)
        #   Block 3: /8 (Stride 2)
        #   Block 4: /16 (Stride 2)
        #   Block 5: /16
        #   Block 6: /32 (Stride 2)
        #   Block 7: /32
        
        # So we need to group layer indices carefully.
        self.encoder_layers = list(self.backbone.features.children())
        
        # Decoder Channels
        # Center: 1280 (if full) or 320 (if features[-1] only). 
        # features[8] is Conv1x1 320->1280.
        # We'll use 1280 as center if we include it, or just 320.
        # Let's use the full features list.
        # x5 (Center): Output of last block (Layer 7 or 8). 
        # Layer 8 is Conv1x1 to 1280. Let's use that as deep feature.
        center_ch = 1280
        
        # Skip connections mapping (Indices based on standard B0):
        # x1: Loop 1 (16ch)
        # x2: Loop 2 (24ch)
        # x3: Loop 3 (40ch)
        # x4: Loop 5 (112ch) -- Wait, stride happens at Loop 4 (to 80) and Loop 6 (to 192).
        # Let's verify stride positions dynamically in forward pass if unsure? 
        # No, strict mapping is better for deployment.
        # Reference: https://github.com/pytorch/vision/blob/main/torchvision/models/efficientnet.py#L46
        # Conf:
        # 1. MBConv1, 16, 1, 1 (s1) -> /2
        # 2. MBConv6, 24, 2, 2 (s2) -> /4
        # 3. MBConv6, 40, 2, 2 (s2) -> /8
        # 4. MBConv6, 80, 3, 2 (s2) -> /16
        # 5. MBConv6, 112, 3, 1 (s1) -> /16
        # 6. MBConv6, 192, 4, 2 (s2) -> /32
        # 7. MBConv6, 320, 1, 1 (s1) -> /32
        
        # So:
        # x1: Indices [0...1] -> 16ch (/2)
        # x2: Indices [2]     -> 24ch (/4)
        # x3: Indices [3]     -> 40ch (/8)
        # x4: Indices [4...5] -> 112ch (/16)
        # x5: Indices [6...7] -> 320ch (/32)
        # Center: Index [8]   -> 1280ch (/32)
        
        # Decoder Config
        self.up_conv1 = ConvBlock(1280, 320)
        self.up_sample1 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True) # -> /16
        # Cat with x4 (112ch)
        
        # 320 + 112 = 432 -> 112
        self.up_conv2 = ConvBlock(432, 112)
        self.up_sample2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True) # -> /8
        # Cat with x3 (40ch)
        
        # 112 + 40 = 152 -> 40
        self.up_conv3 = ConvBlock(152, 40)
        self.up_sample3 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True) # -> /4
        # Cat with x2 (24ch)
        
        # 40 + 24 = 64 -> 24
        self.up_conv4 = ConvBlock(64, 24)
        self.up_sample4 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True) # -> /2
        # Cat with x1 (16ch)
        
        # 24 + 16 = 40 -> 16
        self.up_conv5 = ConvBlock(40, 16)
        self.up_sample5 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True) # -> /1
        
        # Final
        self.final_conv = nn.Conv2d(16, num_classes, kernel_size=1)
        
    def forward(self, x):
        # x: [B, 1, H, W]
        
        # --- Encoder ---
        x = self.encoder_layers[0](x) # Stem: /2, 32
        x = self.encoder_layers[1](x) # Block 1: /2, 16
        x1 = x
        
        x = self.encoder_layers[2](x) # Block 2: /4, 24
        x2 = x
        
        x = self.encoder_layers[3](x) # Block 3: /8, 40
        x3 = x
        
        x = self.encoder_layers[4](x) # Block 4: /16, 80
        x = self.encoder_layers[5](x) # Block 5: /16, 112
        x4 = x
        
        x = self.encoder_layers[6](x) # Block 6: /32, 192
        x = self.encoder_layers[7](x) # Block 7: /32, 320
        x5 = x
        
        x = self.encoder_layers[8](x) # Conv1x1: /32, 1280
        center = x
        
        # --- Decoder ---
        # Up 1
        d1 = self.up_conv1(center) # 1280->320
        # Wait, if x5 is 320, we can skip Conv1x1 and just use x5 as center?
        # But Conv1x1 adds depth. Let's keep it. 
        # Upsample
        d1 = self.up_sample1(d1) # /32 -> /16
        # Size Check
        if d1.size()[2:] != x4.size()[2:]:
            d1 = F.interpolate(d1, size=x4.size()[2:], mode='bilinear', align_corners=True)
        d1_cat = torch.cat([d1, x4], dim=1) # 320+112 = 432
        
        # Up 2
        d2 = self.up_conv2(d1_cat)
        d2 = self.up_sample2(d2) # /16 -> /8
        if d2.size()[2:] != x3.size()[2:]:
            d2 = F.interpolate(d2, size=x3.size()[2:], mode='bilinear', align_corners=True)
        d2_cat = torch.cat([d2, x3], dim=1) # 112+40 = 152
        
        # Up 3
        d3 = self.up_conv3(d2_cat)
        d3 = self.up_sample3(d3) # /8 -> /4
        if d3.size()[2:] != x2.size()[2:]:
            d3 = F.interpolate(d3, size=x2.size()[2:], mode='bilinear', align_corners=True)
        d3_cat = torch.cat([d3, x2], dim=1) # 40+24 = 64
        
        # Up 4
        d4 = self.up_conv4(d3_cat)
        d4 = self.up_sample4(d4) # /4 -> /2
        if d4.size()[2:] != x1.size()[2:]:
            d4 = F.interpolate(d4, size=x1.size()[2:], mode='bilinear', align_corners=True)
        d4_cat = torch.cat([d4, x1], dim=1) # 24+16 = 40
        
        # Up 5
        d5 = self.up_conv5(d4_cat)
        d5 = self.up_sample5(d5) # /2 -> /1
        
        out = self.final_conv(d5)
        return out

def get_efficientnet_unet(num_classes=2):
    return EfficientNetUNet(num_classes=num_classes)

if __name__ == "__main__":
    model = get_efficientnet_unet(num_classes=2)
    x = torch.randn(1, 1, 256, 256)
    y = model(x)
    print("Input:", x.shape)
    print("Output:", y.shape)
