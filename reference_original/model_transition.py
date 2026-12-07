import torch
import torch.nn as nn
import torch.nn.functional as F


class PlanarFlow(nn.Module):
    """
    基于 Planar Flow 思想的自定义转换层。
    对每个隐状态维度，输入 [batch, 1]，输出 [batch, 2, 1]。
    两个输出通道分别对应：
        - 通道 0: 均值修正项 (mu_term)
        - 通道 1: 方差修正系数 (sigma_coefficient)
    这里采用简化的双分支 Planar Flow 结构，用 tanh 保证数值稳定性。
    """

    def __init__(self):
        super(PlanarFlow, self).__init__()
        # 均值分支的参数
        self.w_mu = nn.Parameter(torch.randn(1, 1))
        self.b_mu = nn.Parameter(torch.randn(1))
        self.u_mu = nn.Parameter(torch.randn(1, 1))

        # 方差分支的参数
        self.w_sigma = nn.Parameter(torch.randn(1, 1))
        self.b_sigma = nn.Parameter(torch.randn(1))
        self.u_sigma = nn.Parameter(torch.randn(1, 1))

    def forward(self, z):
        """
        :param z: [batch_size, 1]
        :return: [batch_size, 2, 1]
        """
        # 均值分支: f(z) = z + u * tanh(w * z + b)
        lin_mu = torch.matmul(z, self.w_mu) + self.b_mu  # [batch, 1]
        h_mu = torch.tanh(lin_mu)
        mu_term = z + torch.matmul(h_mu, self.u_mu.t())  # [batch, 1]

        # 方差分支（限制输出幅度，防止方差爆炸）
        lin_sigma = torch.matmul(z, self.w_sigma) + self.b_sigma  # [batch, 1]
        h_sigma = torch.tanh(lin_sigma)
        sigma_term = z + torch.matmul(h_sigma, self.u_sigma.t())  # [batch, 1]
        # 将方差系数限制在 [-0.5, 0.5] 以内，防止递归方差发散
        sigma_term = torch.tanh(sigma_term) * 0.5

        # 堆叠成 [batch, 2, 1]
        out = torch.stack([mu_term, sigma_term], dim=1)
        return out
