import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
import torch.optim as optim
import time
import matplotlib
from .helper import *
from .TensorDataset import CreateTensorDataset
from .load_config import ConfigProcessor
from .model_SElayer import *


def Trainer(config_path):
    """
    pass
    """
    matplotlib.use('Agg')
    configs=ConfigProcessor(config_path)
    pth=configs.cfg.output_path.out_pth
    # 确定模型的维度，确定后续的使用网络格式
    train_data_path=configs.cfg.data.data_path
    if len(train_data_path) == 1:
        train_data_path *= 3
        isotropic = True
    else:
        isotropic = False
    # 加载用于训练的张量数据集
    print('加载用于训练的张量数据集...')
    img_channels = configs.cfg.data.img_channels
    datatype=configs.cfg.data.data_type
    imtype=configs.cfg.data.image_type
    image_size=configs.cfg.data.image_size
    scale=configs.cfg.data.scale
    tensor_dataset = CreateTensorDataset(train_data_path, datatype, image_size, scale)
    # 设置模型的超参数
    z_channels = configs.cfg.model_params.z_channels
    d_kernel=configs.cfg.model_params.d_kernel
    d_stride = configs.cfg.model_params.d_stride
    d_feature_channels = configs.cfg.model_params.d_feature_channels
    d_padding = configs.cfg.model_params.d_padding
    g_scale = configs.cfg.model_params.g_scale
    g_feature_channels = configs.cfg.model_params.g_feature_channels
    Discriminator, Generator = upsample_net(pth, True, imtype ,d_kernel,d_stride,d_feature_channels,d_padding,g_scale,g_feature_channels)

    # 设置模型的训练超参数
    num_gpu = configs.cfg.training_params.num_gpu
    num_epochs = configs.cfg.training_params.num_epochs
    batch_size = configs.cfg.training_params.batch_size
    D_batch_size = configs.cfg.training_params.Discriminator_batch_size
    lr_Generator = configs.cfg.training_params.lr_Generator
    lr_Discriminator = configs.cfg.training_params.lr_Discriminator
    beta1 = configs.cfg.training_params.beta1
    beta2 = configs.cfg.training_params.beta2
    Lambda = configs.cfg.training_params.Lambda
    critic_iters = configs.cfg.training_params.critic_iters
    cudnn.benchmark = configs.cfg.training_params.cudnn_benchmark
    workers = configs.cfg.training_params.workers
    lz = configs.cfg.training_params.lz

    ##Dataloaders for each orientation
    device = torch.device("cuda:0" if(torch.cuda.is_available() and num_gpu > 0) else "cpu")
    print(device, " will be used.\n")

    # D trained using different data for x, y and z directions
    dataloaderx = torch.utils.data.DataLoader(tensor_dataset[0], batch_size=batch_size,
                                              shuffle=True, num_workers=workers)
    dataloadery = torch.utils.data.DataLoader(tensor_dataset[1], batch_size=batch_size,
                                              shuffle=True, num_workers=workers)
    dataloaderz = torch.utils.data.DataLoader(tensor_dataset[2], batch_size=batch_size,
                                              shuffle=True, num_workers=workers)

    # 构造生成式神经网络
    netG = Generator().to(device)
    if ('cuda' in str(device)) and (num_gpu > 1):
        netG = nn.DataParallel(netG, list(range(num_gpu)))
    optG = optim.Adam(netG.parameters(), lr=lr_Generator, betas=(beta1, beta2))
    # 定义三个判别器和其优化方法
    netDs = []
    optDs = []
    for i in range(3):
        netD = Discriminator()
        netD = (nn.DataParallel(netD, list(range(num_gpu)))).to(device)
        netDs.append(netD)
        optDs.append(optim.Adam(netDs[i].parameters(), lr=lr_Discriminator, betas=(beta1, beta2)))
    disc_real_log = []
    disc_fake_log = []
    gp_log = []
    Wass_log = []
    print("Starting Training Loop...")
    #记录训练的时间
    start = time.time()
    for epoch in range(num_epochs):
        # 不同方向的训练数据
        for i, (datax, datay, dataz) in enumerate(zip(dataloaderx, dataloadery, dataloaderz), 1):
            dataset = [datax, datay, dataz]
            #生成噪音数据并生成三维数据
            noise = torch.randn(D_batch_size, z_channels, lz,lz,lz, device=device)
            generated_data = netG(noise).detach()
            # noise:(batch_size,z_channels,lz,lz,lz)
            # generated_data:(batch_size,img_channels,img_size,img_size,img_size)就是生成的立体图像的大小

            # for each dim (d1, d2 and d3 are used as permutations to make 3D volume into a batch of 2D images)
            for dim, (netD, optimizer, data, d1, d2, d3) in enumerate(
                    zip(netDs, optDs, dataset, [2, 3, 4], [3, 2, 2], [4, 4, 3])):
                if isotropic:
                    netD = netDs[0]
                    optimizer = optDs[0]
                netD.zero_grad()
                # 利用真实图像进行训练
                real_data = data[0].to(device)
                out_real = netD(real_data).view(-1).mean()
                # real_data:(batch_size, img_channels , img_size, img_size)
                # out_real: (1) 标量

                generated_data_perm = generated_data.permute(0, d1, 1, d2, d3).reshape(image_size * D_batch_size, img_channels, image_size, image_size)
                out_fake = netD(generated_data_perm).mean()
                gradient_penalty = calc_gradient_penalty(netD, real_data, generated_data_perm[:batch_size],
                                                                      batch_size, image_size,
                                                                      device, Lambda, img_channels)
                disc_cost = out_fake - out_real + gradient_penalty
                # 真实损失加上梯度损失
                disc_cost.backward()
                optimizer.step()

            # 绘图展示
            disc_real_log.append(out_real.item())
            disc_fake_log.append(out_fake.item())
            Wass_log.append(out_real.item() - out_fake.item())
            gp_log.append(gradient_penalty.item())

            #  训练生成器
            if i % int(critic_iters) == 0:
                netG.zero_grad()
                errG = 0
                noise = torch.randn(batch_size, z_channels, lz,lz,lz, device=device)
                generated = netG(noise)

                for dim, (netD, d1, d2, d3) in enumerate(
                        zip(netDs, [2, 3, 4], [3, 2, 2], [4, 4, 3])):
                    if isotropic:
                        #only need one D
                        netD = netDs[0]
                    # permute and reshape to feed to disc
                    generated_data_perm = generated.permute(0, d1, 1, d2, d3).reshape(image_size * batch_size, img_channels, image_size, image_size)
                    output = netD(generated_data_perm)
                    errG -= output.mean()
                    # Calculate gradients for G
                errG.backward()
                optG.step()

            # Output training stats & show imgs
            if i % 25 == 0:
                netG.eval()
                with torch.no_grad():
                    torch.save(netG.state_dict(), pth + '_Gen.pt')
                    torch.save(netD.state_dict(), pth + '_Disc.pt')
                    noise = torch.randn(1, z_channels, lz, lz, lz, device=device)
                    img = netG(noise)
                    # 计算时间
                    steps = len(dataloaderx)
                    show_training_time(steps, time.time(), start, i, epoch, num_epochs)
                    ###保存训练过程中的切面图
                    training_plotter(img, 5, imtype, pth)
                    # 绘制图片
                    dinamic_plot([disc_real_log, disc_fake_log], ['real', 'perp'], pth, 'LossGraph')
                    dinamic_plot([Wass_log], ['Wass Distance'], pth, 'WassGraph')
                    dinamic_plot([gp_log], ['Gradient Penalty'], pth, 'GpGraph')
                netG.train()