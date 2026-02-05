import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class LoRAExpert(nn.Module):
    """
    LoRA-based Expert.
    Uses a low-rank decomposition to approximate a dense layer.
    """
    def __init__(self, in_channels, out_channels, r=8, alpha=16, dropout=0.0):
        super().__init__()
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r
        
        self.lora_A = nn.Linear(in_channels, r, bias=False)
        self.lora_B = nn.Linear(r, out_channels, bias=False)
        self.dropout = nn.Dropout(dropout)
        
        # Initialize
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x):
        x = self.dropout(x)
        return self.lora_B(self.lora_A(x)) * self.scaling

class SpatialMoE(nn.Module):
    """
    Spatial Mixture of Experts with patch-level routing.
    """
    def __init__(self, channels, num_experts=4, k=1, lora_r=8, noisy_gating=False, log_freq=100):
        super().__init__()
        self.channels = channels
        self.k = k
        self.noisy_gating = noisy_gating
        self.log_freq = log_freq
        self.log_counter = 0
        
        # Router: Maps input features to expert weights
        self.router = nn.Linear(channels, num_experts)
        
        # Experts: Implementation using LoRA for parameter efficiency
        self.experts = nn.ModuleList([
            LoRAExpert(channels, channels, r=lora_r) for _ in range(num_experts)
        ])
        
        # Main projection path (representing the 'frozen' backbone or main path if effectively using MoE as residual/parallel)
        # However, usually MoE replaces the MLP. If replacing MLP, we need a main dense path or the experts *are* the path.
        # Given the user description: "Experts by main path side LoRA matrix", it implies a main path + LoRA experts, 
        # OR the experts ARE the LoRA matrices added to the main path?
        # "Each expert is composed of LoRA matrix beside the main path".
        # Let's check the prompt: "Experts composed of LoRA matrix next to main path" 
        # Usually LoRA is added to a frozen weight. Here, if we replace MLP, we probably want:
        # Output = MainMLP(x) + Sum(Gate_i * Expert_i(x)).
        # Or if "Spatial-MoE" replaces the *entire* MLP: 
        # Output = Sum(Gate_i * Expert_i(x)). 
        # Re-reading: "PTv3 treats point cloud as sequence... Embed Spatial-MoE in feature extraction... 
        # Patch-level Routing... LoRA Experts pool... "
        # Typical MoE replaces the FeedForward block. 
        # Standard LoRA: W_0 + B*A.
        # MoE LoRA: W_0 + Sum(Gate_i * B_i * A_i). 
        # This seems to be the logical interpretation: A shared frozen backbone weight (or main path) + dynamic expert adjustments.
        # HOWEVER, in Base Phase, we train PTv3 backbone AND experts. 
        # So I will implement it such that SpatialMoE *wraps* the experts, and we assume an external main path or include it here.
        # For simplicity in replacement, let's assume this module replaces the 'mlp' in Block.
        # The 'mlp' in Block is a PointSequential(MLP).
        # So I should probably include the main MLP here or assume this module returns the *residual* or the *whole* thing.
        # Let's look at `Block` in PTv3. It has `self.mlp`.
        # I will implement SpatialMoE to *contain* the Main MLP (which matches the "main path") plus the Experts.
        
        # To align with "Experts by main path", I will add a `main_mlp` here.
        # BUT, the user prompt says "Experts... composed of LoRA matrix". 
        # If I replace the WHOLE MLP with MoE, then `main_mlp` is the backbone.
        
        # Let's define the experts as the LoRA paths.
        
    def forward(self, x):
        # 1. Routing
        # router_logits: (N, num_experts)
        router_logits = self.router(x)
        
        if self.noisy_gating and self.training:
            # Add noise for exploration (optional, standard MoE trick)
            noise = torch.randn_like(router_logits) * (1.0 / self.experts[0].r) # Scaling noise arbitrarily
            router_logits = router_logits + noise
            
        routing_weights = F.softmax(router_logits, dim=-1) # (N, E)
        
        # Top-k selection
        top_k_weights, top_k_indices = torch.topk(routing_weights, self.k, dim=-1) # (N, k)

        # === 路由分配统计 (频率控制) ===
        if self.training:
            self.log_counter += 1
            if self.log_counter % self.log_freq == 0:
                indices_flat = top_k_indices.view(-1)
                expert_counts = torch.bincount(indices_flat, minlength=len(self.experts))
                dist_str = ", ".join([f"E{i}:{c.item()}" for i, c in enumerate(expert_counts)])
                print(f"[MoE Router] Step {self.log_counter}, Patches: {x.shape[0]}, Dist: [{dist_str}]")
        
        # Normalize top-k weights
        top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)
        
        # 2. Expert Execution: sparse weighted aggregation
        final_output = torch.zeros_like(x)
        
        for k_idx in range(self.k):
            idx = top_k_indices[:, k_idx] # (N,)
            val = top_k_weights[:, k_idx] # (N,)
            
            for expert_idx in range(len(self.experts)):
                mask = (idx == expert_idx)
                if mask.any():
                    inp = x[mask]
                    out_expert = self.experts[expert_idx](inp)
                    final_output[mask] += out_expert * val[mask].unsqueeze(-1)
        
        # 3. 计算负载均衡损失
        lb_loss = self.compute_load_balance_loss(routing_weights, top_k_indices)
                    
        return final_output, routing_weights, lb_loss
    
    def compute_load_balance_loss(self, routing_weights, top_k_indices):
        """
        计算负载均衡辅助损失，鼓励专家被均匀选择。
        公式: L_lb = num_experts * sum(freq_i * prob_i)
        """
        num_experts = len(self.experts)
        
        # 计算每个专家被选中的频率
        indices_flat = top_k_indices.view(-1)
        expert_mask = F.one_hot(indices_flat, num_experts).float()
        expert_counts = expert_mask.sum(dim=0)  # (E,)
        expert_freq = expert_counts / (expert_counts.sum() + 1e-8)
        
        # 计算路由权重的平均值
        expert_prob = routing_weights.mean(dim=0)
        
        # 负载均衡损失: 鼓励均匀分布
        load_balance_loss = (expert_freq * expert_prob).sum() * num_experts
        return load_balance_loss

    def expand_experts(self, num_new=1):
        """
        Freezes current experts and adds new ones.
        Properly handles device placement for new parameters.
        """
        # Get current device from existing parameters
        device = next(self.parameters()).device
        
        # Freeze existing parameters
        for param in self.parameters():
            param.requires_grad = False
            
        # Add new experts and move to correct device
        new_experts = nn.ModuleList([
            LoRAExpert(self.channels, self.channels, r=self.experts[0].r).to(device)
            for _ in range(num_new)
        ])
        self.experts.extend(new_experts)
        
        # Expand router to accommodate new experts
        old_router = self.router
        new_router = nn.Linear(self.channels, len(self.experts)).to(device)
        
        # Copy old weights and initialize new ones
        with torch.no_grad():
            new_router.weight[:old_router.out_features] = old_router.weight
            new_router.bias[:old_router.out_features] = old_router.bias
            nn.init.normal_(new_router.weight[old_router.out_features:], std=0.01)
            nn.init.constant_(new_router.bias[old_router.out_features:], 0)
            
        self.router = new_router
        
        # Unfreeze new experts
        for i in range(len(self.experts) - num_new, len(self.experts)):
            for param in self.experts[i].parameters():
                param.requires_grad = True
                
        # Unfreeze router for flexibility (use distillation loss for stability)
        for param in self.router.parameters():
            param.requires_grad = True
