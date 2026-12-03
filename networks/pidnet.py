
import torch
import torch.nn as nn
import torch.nn.functional as F

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None, no_relu=False):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
        self.stride = stride
        self.no_relu = no_relu

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual

        if self.no_relu:
            return out
        else:
            return self.relu(out)

class Bottleneck(nn.Module):
    expansion = 2

    def __init__(self, inplanes, planes, stride=1, downsample=None, no_relu=True):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride
        self.no_relu = no_relu

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual

        if self.no_relu:
            return out
        else:
            return self.relu(out)

class PAPPM(nn.Module):
    def __init__(self, inplanes, branch_planes, outplanes, BatchNorm=nn.BatchNorm2d):
        super(PAPPM, self).__init__()
        bn_mom = 0.1
        self.scale1 = nn.Sequential(nn.AvgPool2d(kernel_size=5, stride=2, padding=2),
                                    BatchNorm(inplanes, momentum=bn_mom),
                                    nn.ReLU(inplace=True),
                                    nn.Conv2d(inplanes, branch_planes, kernel_size=1, bias=False),
                                    )
        self.scale2 = nn.Sequential(nn.AvgPool2d(kernel_size=9, stride=4, padding=4),
                                    BatchNorm(inplanes, momentum=bn_mom),
                                    nn.ReLU(inplace=True),
                                    nn.Conv2d(inplanes, branch_planes, kernel_size=1, bias=False),
                                    )
        self.scale3 = nn.Sequential(nn.AvgPool2d(kernel_size=17, stride=8, padding=8),
                                    BatchNorm(inplanes, momentum=bn_mom),
                                    nn.ReLU(inplace=True),
                                    nn.Conv2d(inplanes, branch_planes, kernel_size=1, bias=False),
                                    )
        self.scale4 = nn.Sequential(nn.AdaptiveAvgPool2d((1, 1)),
                                    BatchNorm(inplanes, momentum=bn_mom),
                                    nn.ReLU(inplace=True),
                                    nn.Conv2d(inplanes, branch_planes, kernel_size=1, bias=False),
                                    )
        self.scale0 = nn.Sequential(
                                    BatchNorm(inplanes, momentum=bn_mom),
                                    nn.ReLU(inplace=True),
                                    nn.Conv2d(inplanes, branch_planes, kernel_size=1, bias=False),
                                    )
        self.process1 = nn.Sequential(
                                    BatchNorm(branch_planes, momentum=bn_mom),
                                    nn.ReLU(inplace=True),
                                    nn.Conv2d(branch_planes, branch_planes, kernel_size=3, padding=1, bias=False),
                                    )
        self.process2 = nn.Sequential(
                                    BatchNorm(branch_planes, momentum=bn_mom),
                                    nn.ReLU(inplace=True),
                                    nn.Conv2d(branch_planes, branch_planes, kernel_size=3, padding=1, bias=False),
                                    )
        self.process3 = nn.Sequential(
                                    BatchNorm(branch_planes, momentum=bn_mom),
                                    nn.ReLU(inplace=True),
                                    nn.Conv2d(branch_planes, branch_planes, kernel_size=3, padding=1, bias=False),
                                    )
        self.process4 = nn.Sequential(
                                    BatchNorm(branch_planes, momentum=bn_mom),
                                    nn.ReLU(inplace=True),
                                    nn.Conv2d(branch_planes, branch_planes, kernel_size=3, padding=1, bias=False),
                                    )
        self.compression = nn.Sequential(
                                    BatchNorm(branch_planes * 5, momentum=bn_mom),
                                    nn.ReLU(inplace=True),
                                    nn.Conv2d(branch_planes * 5, outplanes, kernel_size=1, bias=False),
                                    )
        self.shortcut = nn.Sequential(
                                    BatchNorm(inplanes, momentum=bn_mom),
                                    nn.ReLU(inplace=True),
                                    nn.Conv2d(inplanes, outplanes, kernel_size=1, bias=False),
                                    )

    def forward(self, x):
        width = x.shape[-1]
        height = x.shape[-2]        
        x_list = []

        x_list.append(self.scale0(x))
        x_list.append(self.process1((F.interpolate(self.scale1(x), size=[height, width], mode='bilinear', align_corners=True)+x_list[0])))
        x_list.append((self.process2((F.interpolate(self.scale2(x), size=[height, width], mode='bilinear', align_corners=True)+x_list[1]))))
        x_list.append(self.process3((F.interpolate(self.scale3(x), size=[height, width], mode='bilinear', align_corners=True)+x_list[2])))
        x_list.append(self.process4((F.interpolate(self.scale4(x), size=[height, width], mode='bilinear', align_corners=True)+x_list[3])))
       
        out = self.compression(torch.cat(x_list, 1)) + self.shortcut(x)
        return out 

class PIDNet(nn.Module):
    def __init__(self, m=2, n=3, num_classes=2, planes=32, ppm_planes=96, head_planes=128, augment=False):
        super(PIDNet, self).__init__()
        self.augment = augment
        
        # I Branch (Integral) - Low Res
        self.conv1 =  nn.Conv2d(1, planes, kernel_size=3, stride=2, padding=1, bias=False) # Modified for 1-channel input
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        
        self.layer1 = self._make_layer(BasicBlock, planes, planes, m)
        self.layer2 = self._make_layer(BasicBlock, planes, planes * 2, m, stride=2)
        self.layer3 = self._make_layer(BasicBlock, planes * 2, planes * 4, n, stride=2)
        self.layer4 = self._make_layer(BasicBlock, planes * 4, planes * 8, n, stride=2)
        
        self.compression3 = nn.Sequential(
                                          nn.BatchNorm2d(planes * 4),
                                          nn.ReLU(inplace=True),
                                          nn.Conv2d(planes * 4, planes * 2, kernel_size=1, bias=False),
                                          )
        self.compression4 = nn.Sequential(
                                          nn.BatchNorm2d(planes * 8),
                                          nn.ReLU(inplace=True),
                                          nn.Conv2d(planes * 8, planes * 2, kernel_size=1, bias=False),
                                          )

        self.pappm = PAPPM(planes * 8, ppm_planes, planes * 4)

        self.final_layer = nn.Sequential(
                                          nn.BatchNorm2d(planes * 4),
                                          nn.ReLU(inplace=True),
                                          nn.Conv2d(planes * 4, planes * 2, kernel_size=1, bias=False),
                                          )
        
        # P Branch (Proportional) - High Res
        self.layer1_p = self._make_layer(BasicBlock, planes, planes, m)
        self.layer2_p = self._make_layer(BasicBlock, planes, planes * 2, m, stride=2)
        self.layer3_p = self._make_layer(BasicBlock, planes * 2, planes * 4, n, stride=2)
        
        self.compress_p = nn.Sequential(
                                        nn.BatchNorm2d(planes * 4),
                                        nn.ReLU(inplace=True),
                                        nn.Conv2d(planes * 4, planes * 2, kernel_size=1, bias=False),
                                        )

        # Segmentation head
        self.bn_seg = nn.BatchNorm2d(planes * 2)
        self.seg_head = nn.Sequential(
                                      nn.Conv2d(planes * 2, head_planes, kernel_size=3, padding=1, bias=False),
                                      nn.BatchNorm2d(head_planes),
                                      nn.ReLU(inplace=True),
                                      nn.Conv2d(head_planes, num_classes, kernel_size=1, padding=0, bias=True) # Final Seg
                                      )

        if self.augment:
             self.seghead_p = nn.Sequential(
                                            nn.BatchNorm2d(planes * 2),
                                            nn.ReLU(inplace=True),
                                            nn.Conv2d(planes * 2, head_planes, kernel_size=3, padding=1, bias=False),
                                            nn.BatchNorm2d(head_planes),
                                            nn.ReLU(inplace=True),
                                            nn.Conv2d(head_planes, num_classes, kernel_size=1, padding=0, bias=True)
                                            )

    def _make_layer(self, block, inplanes, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or inplanes != planes * BasicBlock.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(inplanes, planes * BasicBlock.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * BasicBlock.expansion),
            )

        layers = []
        layers.append(block(inplanes, planes, stride, downsample))
        inplanes = planes * BasicBlock.expansion
        for i in range(1, blocks):
            layers.append(block(inplanes, planes))

        return nn.Sequential(*layers)

    def forward(self, x):
        width_output = x.shape[-1]
        height_output = x.shape[-2]
        
        # x: (B, 1, H, W)
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        
        # P Branch (High Res)
        x_p1 = self.layer1_p(x) # /4
        x_p2 = self.layer2_p(x_p1) # /8
        x_p3 = self.layer3_p(x_p2) # /16
        x_p3 = self.compress_p(x_p3)
        
        # I Branch (Low Res Context)
        x_i1 = self.layer1(x) # /4
        x_i2 = self.layer2(x_i1) # /8
        x_i3 = self.layer3(x_i2) # /16
        x_i4 = self.layer4(x_i3) # /32
        x_i5 = self.pappm(x_i4) # Context
        x_i5 = self.final_layer(x_i5) 
        
        # Fusion P & I
        # x_p3 is at 1/8 resolution. Resize x_i5 (1/32 -> 1/8) to match x_p3.
        x_out = F.interpolate(x_i5, size=[x_p3.size(2), x_p3.size(3)], mode='bilinear', align_corners=True) + x_p3

        seg = self.bn_seg(x_out)
        seg = F.relu(seg)
        seg = self.seg_head(seg)

        # Upsample to Original
        seg = F.interpolate(seg, size=[height_output, width_output], mode='bilinear', align_corners=True)
        return seg

def get_pidnet_s(num_classes=2):
    return PIDNet(m=2, n=3, num_classes=num_classes, planes=32, ppm_planes=96, head_planes=128, augment=False)
