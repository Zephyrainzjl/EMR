import torch
import torch.nn as nn
import torch.nn.functional as F
import pickle

class PixelShuffle3D(nn.Module):
    """
    3D 版 Pixel Shuffle (Voxel Shuffle)。
    将通道维度的数据重排到空间维度 (D, H, W)。
    输入: [N, C * r^3, D, H, W]
    输出: [N, C, D * r, H * r, W * r]
    """
    def __init__(self, upscale_factor):
        super(PixelShuffle3D, self).__init__()
        self.upscale_factor = upscale_factor

    def forward(self, x):
        batch_size, channels, in_depth, in_height, in_width = x.size()
        r = self.upscale_factor
        # 检查通道数是否足够
        if channels % (r ** 3) != 0:
            raise ValueError(f"Input channels {channels} must be divisible by r^3 ({r**3})")
        out_channels = channels // (r ** 3)
        # 1. Reshape: 分解通道
        x = x.view(batch_size, out_channels, r, r, r, in_depth, in_height, in_width)
        # 2. Permute: 重新排列维度
        # [N, C_out, r, r, r, D, H, W] -> [N, C_out, D, r, H, r, W, r]
        x = x.permute(0, 1, 5, 2, 6, 3, 7, 4)
        # 3. View: 合并维度生成最终的高分辨率图
        x = x.contiguous().view(batch_size, out_channels, in_depth * r, in_height * r, in_width * r)
        return x
    
# --- 3D Squeeze-and-Excitation (通道注意力) ---
class SELayer3D(nn.Module):
    def __init__(self, channel, reduction=16):
        super(SELayer3D, self).__init__()
        # 3D 全局平均池化
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        # 两个全连接层(用Conv3d实现1x1卷积)建立通道间的依赖关系
        self.fc = nn.Sequential(
            nn.Conv3d(channel, channel // reduction, kernel_size=1, padding=0, bias=False),
            nn.SiLU(inplace=True),  # 使用 SiLU 代替 ReLU
            nn.Conv3d(channel // reduction, channel, kernel_size=1, padding=0, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _, _ = x.size()
        y = self.avg_pool(x)
        y = self.fc(y)
        # 将学到的通道权重乘回原特征
        return x * y.expand_as(x)

def upsample_net(pth, Training, imtype, d_kernel, d_stride, d_feature_channels, d_padding,
                 g_scale, g_feature_channels):
    
    # ... (参数保存/加载代码保持不变) ...
    params = [d_kernel, d_stride, d_feature_channels, d_padding, g_scale, g_feature_channels]
    if Training:
        with open(pth + '_params.data', 'wb') as filehandle:
            pickle.dump(params, filehandle)
    else:
        with open(pth + '_params.data', 'rb') as filehandle:
            d_kernel, d_stride, d_feature_channels, d_padding, g_scale, g_feature_channels = pickle.load(filehandle)

    class Generator(nn.Module):
        def __init__(self):
            super(Generator, self).__init__()
            self.layers = nn.ModuleList()
            limit = len(g_scale) - 1
            
            for i in range(limit):
                s = g_scale[i] # 上采样倍数 (stride)
                in_ch = g_feature_channels[i]
                out_ch = g_feature_channels[i+1]
                block = []
                
                # --- [修改点]：使用 ConvTranspose3d 替代 PixelShuffle ---
                if s > 1:
                    # k_size = 2 * s
                    # pad = s // 2
                    # block.append(nn.ConvTranspose3d(in_ch, out_ch, kernel_size=k_size, stride=s, padding=pad, bias=False))
                    expansion_channels = out_ch * (s ** 3)
                    block.append(nn.Conv3d(in_ch, expansion_channels, kernel_size=3, stride=1, padding=1, bias=False))
                    # 步骤 2: Pixel Shuffle 重排 (把通道变成空间尺寸)
                    block.append(PixelShuffle3D(upscale_factor=s))
                else:
                    # 如果不需要上采样，使用普通卷积保持尺寸
                    block.append(nn.Conv3d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False))
                
                block.append(nn.BatchNorm3d(out_ch))
                
                # 使用 SiLU (Swish) 激活函数 (保持原有的改进)
                block.append(nn.SiLU(inplace=True))
                
                block.append(SELayer3D(out_ch, reduction=8)) # 可选: 通道注意力
                self.layers.append(nn.Sequential(*block))

            # --- 最后一层 (保持不变，使用 Resize-Convolution) ---
            # 这里通常负责最后的特征平滑和输出映射，保持 Resize-Conv 可以减少最终输出的伪影
            last_s = g_scale[-1]
            in_ch_last = g_feature_channels[-2]
            out_ch_last = g_feature_channels[-1]
            
            if last_s > 1:
                self.final_layer = nn.Sequential(
                    nn.Upsample(scale_factor=last_s, mode='trilinear', align_corners=False),
                    nn.Conv3d(in_ch_last, out_ch_last, kernel_size=3, stride=1, padding=1)
                )
            else:
                self.final_layer = nn.Conv3d(in_ch_last, out_ch_last, kernel_size=3, stride=1, padding=1)

        def forward(self, x):
            for layer in self.layers:
                x = layer(x)
            out = self.final_layer(x)
            return torch.softmax(out, dim=1)

    # --- 判别器 (保持谱归一化改进) ---
    class Discriminator(nn.Module):
        def __init__(self):
            super(Discriminator, self).__init__()
            self.convs = nn.ModuleList()
            for lay, (k, s, p) in enumerate(zip(d_kernel, d_stride, d_padding)):
                self.convs.append(
                    nn.utils.spectral_norm(
                        nn.Conv2d(d_feature_channels[lay], d_feature_channels[lay + 1], k, s, p, bias=False)
                    )
                )

        def forward(self, x):
            for conv in self.convs[:-1]:
                x = F.leaky_relu(conv(x), 0.2, inplace=True)
            x = self.convs[-1](x)
            return x

    return Discriminator, Generator

# dk=[4,4,4,4,4,4]
# ds=[2,2,2,2,2,2]
# df=[3,64,128,256,128,1]
# dp=[1,1,1,1,0]

# gk=[4,4,4,4]
# gs=[2,2,2,2]
# gf=[32,1024,512,128,3]
# gp=[2,2,2,2,3]

# img_size = 64
# z_channels = 32
# img_channels = 3


# # ======================
# # 实例化网络
# # ======================
# D, G = upsample_net(
#     pth="test_project",
#     Training=True,
#     imtype="nphase",
#     d_kernel=dk, d_stride=ds, d_feature_channels=df, d_padding=dp,
#     g_scale=gs, g_feature_channels=gf
# )

# G = G()
# D = D()

# # ======================
# # 测试生成器
# # ======================
# z = torch.randn((8, 32, 4, 4, 4))
# print("Generator input:", z.shape)

# outG = G(z)
# print("Generator output:", outG.shape)  # 期望: (1, 3, 64, 64, 64)

# # ======================
# # 取中间切片 → 判别器
# # ======================
# mid = outG.shape[2] // 2
# slice2d = outG[:, :, mid, :, :]    # (1, 3, 64, 64)
# print("Discriminator input:", slice2d.shape)

# outD = D(slice2d)
# print("Discriminator output:", outD.shape)