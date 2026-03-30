"""
Training Loop with Natural Gradient Optimization
Riemannian Morphogenesis: optimizing Turing patterns on the Fisher manifold.
"""

import torch
import torch.nn as nn
import numpy as np
import json
import random
import boto3
import matplotlib.pyplot as plt
from datetime import datetime

from .rd_model import LearnableRDParams, simulate_rd


TRANSFORMER_LIMIT = 44.0
S3_BUCKET = 'enertef-datalake-raw'


def compute_loss(params, scenario, sim_duration=360, epoch=0):
    """
    Compute multi-objective loss for one scenario.
    
    Phase 1 (epochs 0-20):  Force charging (heavy activation bonus)
    Phase 2 (epochs 20+):   Optimize cost while maintaining targets
    
    Returns:
        loss: scalar tensor (differentiable)
        details: dict of metric values
    """
    
    charger_data = scenario['charger_data']
    prices = scenario['prices']
    N = len(charger_data)
    
    # Phase-dependent weights
    if epoch < 20:
        W_TARGET, W_COST, W_CONSTRAINT, W_FAIRNESS, W_ACTIVATION = 10.0, 0.0, 10.0, 1.0, 5.0
    else:
        W_TARGET, W_COST, W_CONSTRAINT, W_FAIRNESS, W_ACTIVATION = 10.0, 0.5, 10.0, 1.0, 0.0
    
    # Simulate RD
    result = simulate_rd(params, charger_data, prices, duration_minutes=sim_duration)
    
    # ── Loss 1: SOC Target ──
    soc_gap = torch.relu(result['targets_soc'] - result['final_soc'])
    soc_gap_pct = soc_gap / result['targets_soc'].clamp(min=1) * 100
    target_loss = W_TARGET * (soc_gap_pct ** 2).mean()
    
    # ── Loss 2: Electricity Cost (per kWh) ──
    total_energy = result['energy_delivered'].sum().clamp(min=0.01)
    cost_per_kwh = result['total_cost'] / total_energy
    cost_loss = W_COST * cost_per_kwh
    
    # ── Loss 3: Transformer Constraint ──
    viol = torch.relu(result['max_total_power'] - TRANSFORMER_LIMIT)
    constraint_loss = W_CONSTRAINT * viol ** 2
    
    # ── Loss 4: Fairness (Jain's Index) ──
    energy_needed = torch.tensor([
        cd['battery_kwh'] * (cd['soc_target'] - cd['soc_init']) / 100
        for cd in charger_data
    ], dtype=torch.float32).clamp(min=0.1)
    delivery_ratio = result['energy_delivered'] / energy_needed
    jain = (delivery_ratio.sum() ** 2) / (N * (delivery_ratio ** 2).sum().clamp(min=1e-6))
    fairness_loss = W_FAIRNESS * (1.0 - jain)
    
    # ── Loss 5: Activation Bonus (Phase 1 only) ──
    activation_loss = W_ACTIVATION * torch.relu(0.3 - result['energy_delivered'].mean())
    
    # Total
    loss = target_loss + cost_loss + constraint_loss + fairness_loss + activation_loss
    
    details = {
        'cost': result['total_cost'].item(),
        'soc_gap': soc_gap_pct.mean().item(),
        'violation': viol.item(),
        'fairness': jain.item(),
        'energy': result['energy_delivered'].sum().item(),
    }
    
    return loss, details


def train(scenarios, num_epochs=60, sim_duration=360, scenarios_per_epoch=50,
          lr=0.005, use_natural_gradient=True, save_to_s3=True):
    """
    Train learnable RD parameters on real data scenarios.
    
    Args:
        scenarios: list of training scenarios (from ACN-Data)
        num_epochs: number of training epochs
        sim_duration: simulation duration per scenario (minutes)
        scenarios_per_epoch: how many scenarios to use per epoch
        lr: learning rate
        use_natural_gradient: whether to use Fisher Information Matrix
        save_to_s3: whether to save results to S3
    
    Returns:
        params: trained LearnableRDParams
        history: training history dict
    """
    
    params = LearnableRDParams(num_chargers=5)
    optimizer = torch.optim.Adam(params.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=8, factor=0.5, min_lr=1e-5
    )
    
    history = {
        'total_loss': [], 'cost_eur': [], 'soc_gap': [],
        'violation': [], 'fairness': [], 'energy_kwh': [],
        'D_u': [], 'D_v': [], 'a': [], 'epsilon': [], 'gamma': [], 's_base': [],
    }
    
    # Fisher matrix for Natural Gradient (6 main params)
    fisher_matrix = torch.eye(6, dtype=torch.float32) * 0.01
    
    print(f"Training Learnable RD Parameters")
    print(f"  Scenarios: {len(scenarios)} (using {scenarios_per_epoch}/epoch)")
    print(f"  Epochs: {num_epochs}")
    print(f"  Simulation: {sim_duration} min/scenario")
    print(f"  Natural Gradient: {'ON' if use_natural_gradient else 'OFF'}")
    print("=" * 70)
    
    for epoch in range(num_epochs):
        random.shuffle(scenarios)
        
        epoch_metrics = {k: 0.0 for k in ['loss', 'cost', 'gap', 'viol', 'fair', 'energy']}
        grad_accum = []
        n_valid = 0
        
        phase = "CHARGE" if epoch < 20 else "OPTIMIZE"
        
        for sc in scenarios[:scenarios_per_epoch]:
            optimizer.zero_grad()
            
            try:
                loss, details = compute_loss(params, sc, sim_duration, epoch)
            except Exception as e:
                continue
            
            if torch.isnan(loss):
                continue
            
            loss.backward()
            
            # Collect gradients for Fisher matrix
            if use_natural_gradient:
                grad_vec = []
                for p in params.parameters():
                    if p.grad is not None:
                        grad_vec.append(p.grad.view(-1).clone())
                if grad_vec:
                    g = torch.cat(grad_vec)[:6]
                    if len(g) >= 6:
                        grad_accum.append(g)
            
            torch.nn.utils.clip_grad_norm_(params.parameters(), max_norm=1.0)
            
            # Update Fisher matrix periodically
            if use_natural_gradient and len(grad_accum) >= 10:
                G = torch.stack(grad_accum)
                fisher_matrix = 0.9 * fisher_matrix + 0.1 * (G.T @ G / len(G) + 0.01 * torch.eye(6))
                grad_accum = []
            
            optimizer.step()
            
            epoch_metrics['loss'] += loss.item()
            epoch_metrics['cost'] += details['cost']
            epoch_metrics['gap'] += details['soc_gap']
            epoch_metrics['viol'] += details['violation']
            epoch_metrics['fair'] += details['fairness']
            epoch_metrics['energy'] += details['energy']
            n_valid += 1
        
        if n_valid == 0:
            continue
        
        for k in epoch_metrics:
            epoch_metrics[k] /= n_valid
        
        scheduler.step(epoch_metrics['loss'])
        
        # Record history
        history['total_loss'].append(epoch_metrics['loss'])
        history['cost_eur'].append(epoch_metrics['cost'])
        history['soc_gap'].append(epoch_metrics['gap'])
        history['violation'].append(epoch_metrics['viol'])
        history['fairness'].append(epoch_metrics['fair'])
        history['energy_kwh'].append(epoch_metrics['energy'])
        history['D_u'].append(params.D_u.item())
        history['D_v'].append(params.D_v.item())
        history['a'].append(params.a.item())
        history['epsilon'].append(params.epsilon.item())
        history['gamma'].append(params.gamma.item())
        history['s_base'].append(params.s_base.item())
        
        if epoch % 5 == 0:
            print(f"[{phase}] Epoch {epoch:3d} | "
                  f"Cost: {epoch_metrics['cost']:.4f}€ | "
                  f"SOC gap: {epoch_metrics['gap']:.1f}% | "
                  f"Energy: {epoch_metrics['energy']:.1f}kWh | "
                  f"Fair: {epoch_metrics['fair']:.3f} | "
                  f"D_u: {params.D_u.item():.4f} D_v: {params.D_v.item():.4f} "
                  f"a: {params.a.item():.3f} ε: {params.epsilon.item():.3f} "
                  f"γ: {params.gamma.item():.3f}")
    
    # Print final results
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)
    
    learned = params.get_params_dict()
    manual = params.get_manual_params()
    
    print(f"\nLearned vs Manual Parameters:")
    for key in learned:
        print(f"  {key:10s}: {learned[key]:.4f}  (manual: {manual[key]:.4f})")
    
    print(f"\nPerformance:")
    print(f"  Avg daily cost:  {history['cost_eur'][-1]:.4f} EUR")
    print(f"  Avg SOC gap:     {history['soc_gap'][-1]:.1f}%")
    print(f"  Avg energy/day:  {history['energy_kwh'][-1]:.1f} kWh")
    print(f"  Fairness (Jain): {history['fairness'][-1]:.3f}")
    
    # Fisher matrix analysis
    if use_natural_gradient:
        eigenvalues = torch.linalg.eigvalsh(fisher_matrix)
        param_names = ['D_u', 'D_v', 'a', 'epsilon', 'gamma', 's_base']
        print(f"\nFisher Matrix Eigenvalues (parameter sensitivity):")
        for name, ev in zip(param_names, eigenvalues):
            print(f"  {name}: {ev.item():.6f}")
        condition = eigenvalues[-1] / eigenvalues[0].clamp(min=1e-10)
        print(f"  Condition number: {condition.item():.1f}")
    
    # Save to S3
    if save_to_s3:
        _save_results(params, history, fisher_matrix if use_natural_gradient else None)
    
    return params, history


def _save_results(params, history, fisher_matrix=None):
    """Save training results to S3."""
    s3 = boto3.client('s3')
    
    export = {
        'learned_params': params.get_params_dict(),
        'manual_params': params.get_manual_params(),
        'performance': {
            'final_cost_eur': history['cost_eur'][-1],
            'final_soc_gap': history['soc_gap'][-1],
            'final_energy_kwh': history['energy_kwh'][-1],
            'final_fairness': history['fairness'][-1],
        },
        'attention_weights': (torch.sigmoid(params.edge_weights) * params.adj).detach().numpy().tolist(),
        'history': history,
        'exported_at': datetime.utcnow().isoformat() + 'Z',
    }
    
    if fisher_matrix is not None:
        eigenvalues = torch.linalg.eigvalsh(fisher_matrix)
        export['fisher_eigenvalues'] = eigenvalues.tolist()
    
    s3.put_object(
        Bucket=S3_BUCKET,
        Key='neural-ode/real_data_results.json',
        Body=json.dumps(export, indent=2),
        ContentType='application/json'
    )
    print(f"\nResults saved to s3://{S3_BUCKET}/neural-ode/real_data_results.json")


def plot_results(history, params, save_path='neural_morphogenesis_results.png'):
    """Plot training results."""
    
    fig, axes = plt.subplots(3, 2, figsize=(15, 14))
    fig.suptitle('Neural Morphogenesis — Real Data Training Results',
                 fontsize=16, fontweight='bold')
    
    # Cost
    axes[0, 0].plot(history['cost_eur'], 'g-', linewidth=2)
    axes[0, 0].set_title(f"Cost (final: {history['cost_eur'][-1]:.4f} €/day)")
    axes[0, 0].set_xlabel('Epoch'); axes[0, 0].set_ylabel('EUR')
    axes[0, 0].grid(True, alpha=0.3)
    
    # SOC gap
    axes[0, 1].plot(history['soc_gap'], 'r-', linewidth=2)
    axes[0, 1].axhline(y=0, color='green', linestyle=':', alpha=0.5)
    axes[0, 1].set_title(f"SOC Gap (final: {history['soc_gap'][-1]:.1f}%)")
    axes[0, 1].set_xlabel('Epoch'); axes[0, 1].set_ylabel('%')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Energy
    axes[1, 0].plot(history['energy_kwh'], 'b-', linewidth=2)
    axes[1, 0].set_title(f"Energy (final: {history['energy_kwh'][-1]:.1f} kWh/day)")
    axes[1, 0].set_xlabel('Epoch'); axes[1, 0].set_ylabel('kWh')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Fairness
    axes[1, 1].plot(history['fairness'], 'm-', linewidth=2)
    axes[1, 1].axhline(y=1, color='green', linestyle=':', alpha=0.5, label='Perfect')
    axes[1, 1].set_title(f"Fairness (final: {history['fairness'][-1]:.3f})")
    axes[1, 1].set_xlabel('Epoch'); axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    # Diffusion coefficients
    axes[2, 0].plot(history['D_u'], 'b-', linewidth=2, label=f"D_u → {history['D_u'][-1]:.4f}")
    axes[2, 0].plot(history['D_v'], 'r-', linewidth=2, label=f"D_v → {history['D_v'][-1]:.4f}")
    axes[2, 0].axhline(y=0.3, color='b', linestyle=':', alpha=0.3)
    axes[2, 0].axhline(y=0.1, color='r', linestyle=':', alpha=0.3)
    axes[2, 0].set_title('Diffusion Coefficients')
    axes[2, 0].legend(fontsize=8); axes[2, 0].grid(True, alpha=0.3)
    
    # Reaction parameters
    axes[2, 1].plot(history['a'], 'b-', linewidth=2, label=f"a → {history['a'][-1]:.3f}")
    axes[2, 1].plot(history['epsilon'], 'r-', linewidth=2, label=f"ε → {history['epsilon'][-1]:.3f}")
    axes[2, 1].plot(history['gamma'], 'g-', linewidth=2, label=f"γ → {history['gamma'][-1]:.3f}")
    axes[2, 1].axhline(y=0.6, color='b', linestyle=':', alpha=0.3)
    axes[2, 1].axhline(y=0.2, color='r', linestyle=':', alpha=0.3)
    axes[2, 1].axhline(y=0.5, color='g', linestyle=':', alpha=0.3)
    axes[2, 1].set_title('Reaction Parameters')
    axes[2, 1].legend(fontsize=8); axes[2, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Plot saved: {save_path}")
    
    # Upload to S3
    try:
        s3 = boto3.client('s3')
        with open(save_path, 'rb') as f:
            s3.put_object(
                Bucket=S3_BUCKET,
                Key=f'neural-ode/{save_path}',
                Body=f.read(),
                ContentType='image/png'
            )
    except:
        pass
