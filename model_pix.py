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

def upsample_net(pth, Training, imtype, d_kernel,d_stride,d_feature_channels,d_padding,
                     g_scale,g_feature_channels):
    """
    定义生成器和判别器
    :param Training: 如果是训练阶段，我们保存参数；如果不是，则从之前加载参数。
    这可以保持旧模型参数的一致性
    """
    #save params
    params = [d_kernel,d_stride,d_feature_channels,d_padding,g_scale,g_feature_channels]
    # if fresh training, save params
    if Training:
        with open(pth + '_params.data', 'wb') as filehandle:
            # store the data as binary data stream
            pickle.dump(params, filehandle)
    # if loading model, load the associated params file
    else:
        with open(pth + '_params.data', 'rb') as filehandle:
            # read the data as binary data stream
            d_kernel,d_stride,d_feature_channels,d_padding,g_scale,g_feature_channels  = pickle.load(filehandle)

    # Make nets
    class Generator(nn.Module):
        def __init__(self):
            super(Generator, self).__init__()
            self.layers = nn.ModuleList()
            
            # limit = 总层数 - 1 (中间层)
            limit = len(g_scale) - 1
            
            for i in range(limit):
                s = g_scale[i]
                in_ch = g_feature_channels[i]
                out_ch = g_feature_channels[i+1]
                
                block = []
                
                # --- 核心修改部分 ---
                if s > 1:
                    # 如果需要上采样，使用 Pixel Shuffle 策略
                    # 步骤 1: 卷积扩展通道。
                    # 要输出 out_ch 通道且放大 s 倍，需要先卷积出 out_ch * (s^3) 个通道
                    expansion_channels = out_ch * (s ** 3)
                    
                    block.append(nn.Conv3d(in_ch, expansion_channels, kernel_size=3, stride=1, padding=1, bias=False))
                    
                    # 步骤 2: Pixel Shuffle 重排 (把通道变成空间尺寸)
                    block.append(PixelShuffle3D(upscale_factor=s))
                    
                else:
                    # 如果不需要上采样 (s=1)，直接普通卷积
                    block.append(nn.Conv3d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False))
                
                # 3. BatchNorm + ReLU
                block.append(nn.BatchNorm3d(out_ch))
                block.append(nn.ReLU(inplace=True))
                self.layers.append(nn.Sequential(*block))

            # --- 最后一层 (Feature -> Image) ---
            last_s = g_scale[-1]
            in_ch_last = g_feature_channels[-2]
            out_ch_last = g_feature_channels[-1]
            
            # 最后一层也应用 Pixel Shuffle 逻辑
            if last_s > 1:
                self.final_layer = nn.Sequential(
                    # 扩展通道: Out * s^3
                    nn.Conv3d(in_ch_last, out_ch_last * (last_s ** 3), kernel_size=3, stride=1, padding=1),
                    # 重排
                    PixelShuffle3D(upscale_factor=last_s)
                )
            else:
                # 不变尺寸
                self.final_layer = nn.Conv3d(in_ch_last, out_ch_last, kernel_size=3, stride=1, padding=1)

        def forward(self, x):
            # 1. 通过所有隐藏层
            for layer in self.layers:
                x = layer(x)
            # 2. 最后一层 (包含上采样和映射到输出通道)
            out = self.final_layer(x)
            # 3. Softmax 输出
            return torch.softmax(out, dim=1)

    class Discriminator(nn.Module):
        def __init__(self):
            super(Discriminator, self).__init__()
            self.convs = nn.ModuleList()
            for lay, (k, s, p) in enumerate(zip(d_kernel, d_stride, d_padding)):
                self.convs.append(nn.Conv2d(d_feature_channels[lay], d_feature_channels[lay + 1], k, s, p, bias=False))

        def forward(self, x):
            for conv in self.convs[:-1]:
                x = F.relu_(conv(x))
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