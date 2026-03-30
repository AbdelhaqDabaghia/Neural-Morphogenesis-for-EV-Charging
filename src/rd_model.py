"""
Learnable Reaction-Diffusion Model
Turing-inspired RD with learnable parameters + Natural Gradient optimization.
"""

import torch
import torch.nn as nn
import numpy as np
import math
import random


class LearnableRDParams(nn.Module):
    """
    Learnable Reaction-Diffusion parameters for Turing pattern formation.
    
    The FitzHugh-Nagumo equations:
        du_i/dt = D_u * Laplacian(u_i) + u_i*(1-u_i)*(u_i - a) - v_i + s(t)
        dv_i/dt = D_v * Laplacian(v_i) + epsilon*(u_i - gamma*v_i)
    
    Parameters D_u, D_v, a, epsilon, gamma, s_base are learnable.
    Edge attention weights are also learnable (graph structure).
    """
    
    def __init__(self, num_chargers=5):
        super().__init__()
        
        self.num_chargers = num_chargers
        
        # Learnable RD parameters (initialized at manual values)
        self.log_D_u = nn.Parameter(torch.tensor(math.log(0.3), dtype=torch.float32))
        self.log_D_v = nn.Parameter(torch.tensor(math.log(0.1), dtype=torch.float32))
        self.raw_a = nn.Parameter(torch.tensor(0.6, dtype=torch.float32))
        self.raw_epsilon = nn.Parameter(torch.tensor(0.2, dtype=torch.float32))
        self.raw_gamma = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
        self.raw_s_base = nn.Parameter(torch.tensor(0.1, dtype=torch.float32))
        
        # Learnable attention weights per edge
        self.edge_weights = nn.Parameter(
            torch.ones(num_chargers, num_chargers, dtype=torch.float32) * 0.5
        )
        
        # Fixed adjacency matrix (network topology)
        adj = torch.zeros(num_chargers, num_chargers, dtype=torch.float32)
        adj[0, 1] = 1; adj[0, 2] = 1       # C001 ↔ C002, C003
        adj[1, 0] = 1; adj[1, 2] = 1       # C002 ↔ C001, C003
        adj[2, 0] = 1; adj[2, 1] = 1; adj[2, 3] = 1  # C003 ↔ C001, C002, C004
        adj[3, 2] = 1; adj[3, 4] = 1       # C004 ↔ C003, C005
        adj[4, 3] = 1                       # C005 ↔ C004
        self.register_buffer('adj', adj)
    
    @property
    def D_u(self): return torch.exp(self.log_D_u)
    
    @property
    def D_v(self): return torch.exp(self.log_D_v)
    
    @property
    def a(self): return torch.sigmoid(self.raw_a)
    
    @property
    def epsilon(self): return torch.sigmoid(self.raw_epsilon) * 0.5
    
    @property
    def gamma(self): return torch.sigmoid(self.raw_gamma)
    
    @property
    def s_base(self): return torch.sigmoid(self.raw_s_base) * 0.2
    
    def get_attention(self):
        return torch.sigmoid(self.edge_weights) * self.adj
    
    def get_params_dict(self):
        return {
            'D_u': self.D_u.item(),
            'D_v': self.D_v.item(),
            'a': self.a.item(),
            'epsilon': self.epsilon.item(),
            'gamma': self.gamma.item(),
            's_base': self.s_base.item(),
        }
    
    def get_manual_params(self):
        return {
            'D_u': 0.3, 'D_v': 0.1,
            'a': 0.6, 'epsilon': 0.2,
            'gamma': 0.5, 's_base': 0.1,
        }


def simulate_rd(params, charger_data, prices_24h, duration_minutes=360,
                transformer_limit=44.0):
    """
    Simulate Reaction-Diffusion for a complete charging session.
    
    All operations are differentiable for backpropagation.
    
    Args:
        params: LearnableRDParams instance
        charger_data: list of dicts with soc_init, soc_target, max_power, battery_kwh
        prices_24h: list of 24 hourly prices (EUR/MWh)
        duration_minutes: simulation length
        transformer_limit: max total power (kW)
    
    Returns:
        dict with total_cost, energy_delivered, final_soc, etc.
    """
    
    N = len(charger_data)
    dt = 1.0
    
    # Get learnable parameters
    D_u = params.D_u
    D_v = params.D_v
    a = params.a
    eps = params.epsilon
    gamma = params.gamma
    s_base = params.s_base
    
    # Attention-weighted adjacency
    attn = params.get_attention()
    row_sum = attn.sum(dim=1, keepdim=True).clamp(min=1e-6)
    attn_norm = attn / row_sum
    
    # Prices
    prices = torch.tensor(prices_24h, dtype=torch.float32)
    p_min = prices.min()
    p_max = prices.max()
    p_range = (p_max - p_min).clamp(min=1.0)
    
    # Physical properties
    max_powers = torch.tensor([cd['max_power'] for cd in charger_data], dtype=torch.float32)
    batteries = torch.tensor([cd['battery_kwh'] for cd in charger_data], dtype=torch.float32)
    targets_soc = torch.tensor([cd['soc_target'] for cd in charger_data], dtype=torch.float32)
    
    # Initialize states from real data
    soc = torch.tensor([cd['soc_init'] for cd in charger_data], dtype=torch.float32)
    u = torch.full((N,), 0.7, dtype=torch.float32)
    v = torch.zeros(N, dtype=torch.float32)
    for i in range(N):
        gap = (charger_data[i]['soc_target'] - charger_data[i]['soc_init']) / 100.0
        v[i] = max(0, min(1, 1.0 - gap))
    
    # Connection schedule from real arrival/departure
    arrival_min = [int(cd.get('arrival_hour', 8) * 60) for cd in charger_data]
    departure_min = [int(cd.get('departure_hour', 17) * 60) for cd in charger_data]
    
    total_cost = torch.tensor(0.0, dtype=torch.float32)
    energy_delivered = torch.zeros(N, dtype=torch.float32)
    max_total_power = torch.tensor(0.0, dtype=torch.float32)
    
    for t in range(duration_minutes):
        hour = (t // 60) % 24
        
        # Connection status
        connected = torch.ones(N, dtype=torch.float32)
        for i in range(N):
            arr = arrival_min[i]
            dep = departure_min[i]
            if dep > arr:
                if t > (dep - arr):
                    connected[i] = 0
        
        # Price signal
        price = prices[min(hour, 23)]
        signal = s_base * (1.0 - (price - p_min) / p_range)
        
        # ── Reaction-Diffusion equations ──
        u_mean = torch.matmul(u, attn_norm.T)
        lap_u = u_mean - u
        v_mean = torch.matmul(v, attn_norm.T)
        lap_v = v_mean - v
        
        f_uv = u * (1 - u) * (u - a) - v + signal
        g_uv = eps * (u - gamma * v)
        
        u_new = u + dt * (D_u * lap_u + f_uv)
        v_new = v + dt * (D_v * lap_v + g_uv)
        
        u = (u_new * connected).clamp(0, 1)
        v = v_new.clamp(0, 1)
        
        # CC-CV power curve
        cc_cv = torch.ones(N, dtype=torch.float32)
        for i in range(N):
            s_val = soc[i].item()
            if s_val >= 90:
                cc_cv[i] = 0.2
            elif s_val >= 80:
                cc_cv[i] = 1.0 - 0.8 * (s_val - 80) / 10.0
        
        power = u * max_powers * cc_cv * connected
        
        # Transformer constraint (differentiable)
        total_power = power.sum()
        if total_power > transformer_limit:
            power = power * (transformer_limit / total_power.clamp(min=0.01))
            total_power = power.sum()
        
        max_total_power = torch.max(max_total_power, total_power)
        
        # Energy and SOC update
        energy_step = power * (1.0 / 60.0) * 0.92
        energy_delivered = energy_delivered + energy_step.detach()
        
        for i in range(N):
            if soc[i] < targets_soc[i] and connected[i] > 0:
                delta = (energy_step[i].item() / batteries[i].item()) * 100
                soc[i] = min(100, soc[i] + delta)
        
        # Update flexibility from SOC
        for i in range(N):
            v[i] = max(0, min(1, 1.0 - (targets_soc[i].item() - soc[i].item()) / 100.0))
        
        # Cost
        minute_cost = (total_power * price / 1000.0) * (1.0 / 60.0)
        total_cost = total_cost + minute_cost
    
    return {
        'total_cost': total_cost,
        'energy_delivered': energy_delivered,
        'final_soc': soc.clone(),
        'targets_soc': targets_soc,
        'max_total_power': max_total_power,
    }
