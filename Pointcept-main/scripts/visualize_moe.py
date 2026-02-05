
import torch
import torch.nn as nn
import numpy as np
import os
import sys

# Add root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from pointcept.utils.config import Config
from pointcept.models.builder import build_model
from pointcept.models.utils.structure import Point

def visualize_moe(cfg_path):
    print(f"Loading config from {cfg_path}")
    cfg = Config.fromfile(cfg_path)
    
    # Mock Dataset info usually provided by dataset builder
    # We just build model
    model = build_model(cfg.model)
    model.cuda()
    model.eval()
    
    print("Model built successfully.")
    
    # Create Mock Data (N points, C channels)
    num_points = 10000
    coords = torch.rand(num_points, 3).cuda() * 10
    feats = torch.rand(num_points, 6).cuda()
    offset = torch.tensor([num_points], dtype=torch.int32).cuda()
    
    data_dict = dict(
        coord=coords,
        feat=feats,
        offset=offset,
        grid_size=0.04
    )
    
    # Run Forward
    print("Running forward pass...")
    with torch.no_grad():
        # return_point=True needed to get routing weights
        output = model(data_dict, return_point=True)
        
    point = output.get("point")
    if point is None:
        print("Error: Point key not found in output.")
        return

    if "routing_weights" in point.keys():
        print("Success! Routing Weights Found.")
        weights_list = point["routing_weights"]
        print(f"Number of MoE layers with weights captured: {len(weights_list)}")
        
        for i, w in enumerate(weights_list):
            print(f"Layer {i} Weights Shape: {w.shape}")
            # Identify max expert
            max_expert = w.argmax(dim=-1)
            print(f"Layer {i} Expert Distribution: {torch.bincount(max_expert, minlength=w.shape[-1])}")
            
        print("Verification Complete: Data flows correctly to MoE and weights are captured.")
    else:
        print("Error: Routing weights not found in output Point object.")
        print("Available keys:", point.keys())

if __name__ == "__main__":
    visualize_moe("configs/s3dis/semseg-ptv3-moe-incremental.py")
