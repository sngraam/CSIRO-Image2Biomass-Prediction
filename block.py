
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

class MLP(nn.Module):
    def __init__(self, in_dim: int, h: float = 2/3, dropout: float = 0.2):
        super().__init__()
        hidden_dim = int(in_dim * 4 * h)

        self.w1 = nn.Linear(in_dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(in_dim, hidden_dim, bias=False)
        self.w3 = nn.Linear(hidden_dim, 1, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.dropout(F.silu(self.w1(x)) * self.w2(x))
        return F.softplus(self.w3(x))

class LocalMambaBlock(nn.Module):
    def __init__(self, dim, kernel_size=5, dropout=0.0):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.dwconv = nn.Conv1d(
            dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim)
        
        self.gate = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        shortcut = x
        x = self.norm(x)
        g = torch.sigmoid(self.gate(x))
        
        x = x * g
        x = x.transpose(1, 2) 
        x = self.dwconv(x)
        x = x.transpose(1, 2) 
        
        x = self.proj(x)
        x = self.drop(x)
        return shortcut + x
    
class SinkhornKnopp(nn.Module):
    def __init__(self, iterations=20, epsilon=1e-6):
        super().__init__()
        self.iterations = iterations
        self.epsilon = epsilon

    def forward(self, log_matrix):
        matrix = torch.exp(log_matrix)
        for _ in range(self.iterations):
            matrix = matrix / (matrix.sum(dim=-1, keepdim=True) + self.epsilon)
            matrix = matrix / (matrix.sum(dim=-2, keepdim=True) + self.epsilon)
        return matrix

class AttentionHead(nn.Module):
    def __init__(self, dim, heads=4, dropout=0.1):
        super().__init__()
        self.dim = dim
        self.heads = heads
        
        if dim % heads != 0:
            self.internal_dim = (dim // heads + 1) * heads
            self.in_proj = nn.Linear(dim, self.internal_dim)
            self.out_proj = nn.Linear(self.internal_dim, dim)
        else:
            self.internal_dim = dim
            self.in_proj = nn.Identity()
            self.out_proj = nn.Identity()

        self.norm1 = nn.LayerNorm(self.internal_dim)
        self.attn = nn.MultiheadAttention(
            self.internal_dim, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(self.internal_dim)
        self.ff = nn.Sequential(
            nn.Linear(self.internal_dim, self.internal_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.internal_dim // 2, self.internal_dim),
        )

        self.head = nn.Linear(dim, 1)

    def forward(self, x):
        is_2d = x.dim() == 2
        if is_2d:
            x_in = x.unsqueeze(1) 
        else:
            x_in = x
            
        x_proj = self.in_proj(x_in)
        h = self.norm1(x_proj)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x_proj = x_proj + attn_out
        x_proj = x_proj + self.ff(self.norm2(x_proj))
        
        x_out = self.out_proj(x_proj)
        
        if is_2d:
            x_out = x_out.squeeze(1)
            
        return self.head(x_out)

class mHCBlock(nn.Module):
    def __init__(self, layer_module, input_dim, expansion_rate=4, init_alpha=0.01):
        super().__init__()
        self.layer_func = layer_module
        self.n = expansion_rate
        self.hidden_dim = self.n * input_dim
        
        self.norm = nn.RMSNorm(self.hidden_dim, eps=1e-6)
        
        # Mappings
        self.phi_pre = nn.Linear(self.hidden_dim, self.n, bias=False)
        self.phi_post = nn.Linear(self.hidden_dim, self.n, bias=False)
        self.phi_res = nn.Linear(self.hidden_dim, self.n * self.n, bias=False)

        self.alpha_pre = nn.Parameter(torch.tensor(init_alpha))
        self.b_pre = nn.Parameter(torch.zeros(1, self.n))
        
        self.alpha_post = nn.Parameter(torch.tensor(init_alpha))
        self.b_post = nn.Parameter(torch.zeros(1, self.n))
        
        self.alpha_res = nn.Parameter(torch.tensor(init_alpha))
        self.b_res = nn.Parameter(torch.zeros(1, self.n, self.n))

        self.sinkhorn = SinkhornKnopp(iterations=20)

    def forward(self, x):
        B, S, n, C = x.shape
        x_flat = x.view(B, S, -1)
        x_norm = self.norm(x_flat)

        # Calculate coefficients
        h_pre = torch.sigmoid(self.alpha_pre * self.phi_pre(x_norm) + self.b_pre).unsqueeze(-2)
        h_post = 2 * torch.sigmoid(self.alpha_post * self.phi_post(x_norm) + self.b_post).unsqueeze(-2)
        
        h_res_raw = (self.alpha_res * self.phi_res(x_norm)).view(B, S, n, n) + self.b_res
        H_res = self.sinkhorn(h_res_raw)

        layer_in = torch.matmul(h_pre, x).squeeze(-2)
        layer_out = self.layer_func(layer_in) 
        
        residual_branch = h_post.transpose(-1, -2) * layer_out.unsqueeze(-2)
        mixed_stream = torch.matmul(H_res, x)

        return mixed_stream + residual_branch

class DesMamba(nn.Module):
    def __init__(self, dim, kernel_size=5, dropout=0.0):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.dwconv = nn.Conv1d(
            dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim)
        
        self.gate = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = self.norm(x)
        g = torch.sigmoid(self.gate(x))
        x = x * g

        x = x.transpose(1, 2) 
        x = self.dwconv(x)
        x = x.transpose(1, 2)
        
        x = self.proj(x)
        x = self.drop(x)
        return x 
