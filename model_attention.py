import torch
import torch.nn as nn
import torch.nn.functional as F
import pickle
import numpy as np
from torch.nn.utils import spectral_norm

# =========================================================================
# 1. 基础网络组件 (保持不变)
# =========================================================================

class ResBlock3D(nn.Module):
    def __init__(self, in_channels, out_channels, upsample=False):
        super().__init__()
        self.upsample = upsample
        self.conv1 = nn.Conv3d(in_channels, out_channels, 3, 1, 1)
        self.conv2 = nn.Conv3d(out_channels, out_channels, 3, 1, 1)
        self.bn1 = nn.BatchNorm3d(in_channels)
        self.bn2 = nn.BatchNorm3d(out_channels)
        self.shortcut = nn.Sequential()
        if upsample or in_channels != out_channels:
            layers = []
            if upsample:
                layers.append(nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False))
            layers.append(nn.Conv3d(in_channels, out_channels, 1, 1, 0)) 
            self.shortcut = nn.Sequential(*layers)

    def forward(self, x):
        h = F.relu(self.bn1(x))
        if self.upsample:
            h = F.interpolate(h, scale_factor=2, mode='trilinear', align_corners=False)
        h = self.conv1(h)
        h = self.conv2(F.relu(self.bn2(h)))
        return h + self.shortcut(x)

class ResBlock2D_SN(nn.Module):
    def __init__(self, in_channels, out_channels, downsample=False):
        super().__init__()
        self.downsample = downsample
        self.conv1 = spectral_norm(nn.Conv2d(in_channels, out_channels, 3, 1, 1))
        self.conv2 = spectral_norm(nn.Conv2d(out_channels, out_channels, 3, 1, 1))
        self.shortcut = nn.Sequential()
        if downsample or in_channels != out_channels:
            layers = []
            if downsample:
                layers.append(nn.AvgPool2d(2))
            layers.append(spectral_norm(nn.Conv2d(in_channels, out_channels, 1, 1, 0)))
            self.shortcut = nn.Sequential(*layers)

    def forward(self, x):
        h = F.leaky_relu(x, 0.2)
        h = self.conv1(h)
        h = F.leaky_relu(h, 0.2)
        h = self.conv2(h)
        if self.downsample:
            h = F.avg_pool2d(h, 2)
        return h + self.shortcut(x)

class SelfAttention(nn.Module):
    def __init__(self, in_dim, is_3d=False):
        super().__init__()
        self.chanel_in = in_dim
        conv_nd = nn.Conv3d if is_3d else nn.Conv2d
        self.query_conv = spectral_norm(conv_nd(in_dim, in_dim // 8, 1))
        self.key_conv = spectral_norm(conv_nd(in_dim, in_dim // 8, 1))
        self.value_conv = spectral_norm(conv_nd(in_dim, in_dim, 1))
        self.gamma = nn.Parameter(torch.zeros(1))
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        batch, C, *spatial = x.size()
        N = np.prod(spatial)
        proj_query = self.query_conv(x).view(batch, -1, N).permute(0, 2, 1)
        proj_key = self.key_conv(x).view(batch, -1, N)
        energy = torch.bmm(proj_query, proj_key)
        attention = self.softmax(energy)
        proj_value = self.value_conv(x).view(batch, -1, N)
        out = torch.bmm(proj_value, attention.permute(0, 2, 1))
        out = out.view(batch, C, *spatial)
        return self.gamma * out + x

# =========================================================================
# 2. 模型构建函数 (完全参数化)
# =========================================================================

def create_model(pth, Training, imtype,
                        g_features,         # List[int]: [Z_in, H1, H2, ..., Img_Out]
                        d_features,         # List[int]: [Img_In, H1, H2, ..., Score_Out]
                        use_attn=True):
    """
    g_features: 列表，例如 [32, 64, 128, 256, 3]
                含义: 输入Z(32) -> 64 -> 128 -> 256 -> 输出Image(3)
    d_features: 列表，例如 [3, 64, 128, 256, 1]
                含义: 输入Image(3) -> 64 -> 128 -> 256 -> 输出Score(1)
    """
    # 保存参数 (只保存列表，维度信息隐含在列表中)
    params = [g_features, d_features, use_attn]
    if Training:
        with open(pth + '_params.data', 'wb') as filehandle:
            pickle.dump(params, filehandle)
    else:
        try:
            with open(pth + '_params.data', 'rb') as filehandle:
                g_features, d_features, use_attn = pickle.load(filehandle)
        except FileNotFoundError:
            print("Warning: Params file not found, using input args.")

    # --- 生成器 ---
    class Generator_net(nn.Module):
        def __init__(self):
            super(Generator_net, self).__init__()
            
            self.layers = nn.ModuleList()
            
            # 1. 初始转换: g_features[0] (Z) -> g_features[1]
            # 这里不做上采样，只是特征映射
            self.init_conv = nn.Conv3d(g_features[0], g_features[1], 3, 1, 1)
            in_ch = g_features[1]
            
            # 2. 中间 ResBlocks: g_features[1] -> ... -> g_features[-2]
            # 列表中的每一层跳跃代表一次上采样 (Scale x2)
            # 例如 features=[32, 64, 128, 3]，中间部分是 64->128
            hidden_layers = g_features[1:-1] # 去掉头(Z)和尾(Img)
            
            for i in range(len(hidden_layers) - 1):
                out_ch = hidden_layers[i+1]
                self.layers.append(ResBlock3D(in_ch, out_ch, upsample=True))
                
                # Attention 通常加在中间某层
                if use_attn and i == 1: 
                    self.layers.append(SelfAttention(out_ch, is_3d=True))
                in_ch = out_ch
            
            # 3. 输出层: g_features[-2] -> g_features[-1] (Img_Channels)
            out_img_ch = g_features[-1]
            self.final_bn = nn.BatchNorm3d(in_ch)
            self.final_conv = nn.Conv3d(in_ch, out_img_ch, 3, 1, 1)
            
        def forward(self, x):
            # x: (Batch, g_features[0], lz, lz, lz)
            h = self.init_conv(x)
            
            for layer in self.layers:
                h = layer(h)
                
            h = F.relu(self.final_bn(h))
            out = self.final_conv(h)
            
            # 输出概率分布 (针对 n-phase)
            return torch.softmax(out, dim=1) 

    # --- 判别器 ---
    class Discriminator_net(nn.Module):
        def __init__(self):
            super(Discriminator_net, self).__init__()
            
            self.layers = nn.ModuleList()
            
            # 1. 输入层: d_features[0] (Img) -> d_features[1]
            self.layers.append(nn.Conv2d(d_features[0], d_features[1], 3, 1, 1))
            in_ch = d_features[1]
            
            # 2. 中间 ResBlocks: d_features[1] -> ... -> d_features[-2]
            # 列表每一层跳跃代表一次下采样
            hidden_layers = d_features[1:-1] # 去掉头(Img)和尾(Score)
            
            for i in range(len(hidden_layers) - 1):
                out_ch = hidden_layers[i+1]
                self.layers.append(ResBlock2D_SN(in_ch, out_ch, downsample=True))
                
                if use_attn and i == 1:
                    self.layers.append(SelfAttention(out_ch, is_3d=False))
                in_ch = out_ch
            # 3. 输出层: g_features[-2] -> d_features[-1] (通常为1)
            out_score_ch = d_features[-1]
            # 配合 AdaptiveAvgPool，使用 1x1 卷积
            self.final_conv = spectral_norm(nn.Conv2d(in_ch, out_score_ch, 1, 1, 0))

        def forward(self, x):
            # x: (Batch, d_features[0], H, W)
            h = x
            for layer in self.layers:
                h = layer(h)
            
            h = F.leaky_relu(h, 0.2)
            
            # 全局平均池化 -> (B, C, 1, 1)
            h = F.adaptive_avg_pool2d(h, 1)
            
            # 映射到分数 -> (B, 1, 1, 1)
            h = self.final_conv(h)
            
            return h

    return Discriminator_net, Generator_net

# 定义参数列表
# G: 32(In) -> 64 -> 128 -> 256 -> 3(Out)
g_feats = [32, 64, 32, 32, 16, 16, 3]

# D: 3(In) -> 64 -> 128 -> 256 -> 1(Out)
d_feats = [3, 16, 32, 64, 1]

# 创建
# D_cls, G_cls = create_model(
#     pth='output/model',
#     Training=True,
#     imtype='categorical',
#     g_features=g_feats,
#     d_features=d_feats
# )

# netG = G_cls()
# netD = D_cls()

# # 验证
# # 注意：lz=4 不需要传给模型，但生成输入数据时要用到
# z = torch.randn(8, 32, 4, 4, 4)
# fake = netG(z)
# print(f"G output: {fake.shape}") # 应该输出 (8, 3, 32, 32, 32)
# # (从 4->8->16->32，共3次上采样，对应列表中间部分长度)

# score = netD(torch.randn(8, 3, 64, 64))
# print(f"D output: {score.shape}") # 应该输出 (8, 1, 1, 1)