
import os
import subprocess
import sys

def run_command(cmd):
    print(f"Running: {cmd}")
    ret = subprocess.call(cmd, shell=True)
    if ret != 0:
        print(f"Error executing command: {cmd}")
        sys.exit(ret)

def main():
    config_file = "configs/s3dis/semseg-ptv3-moe-incremental.py"
    num_gpus = 1 # Modify as needed
    
    # Phase 1: Base Training
    print("=== Starting Phase 1: Base Training (Classes 0-9) ===")
    # We override config params via command line or ensure config default is 'base'
    cmd_base = f"python tools/train.py --config-file {config_file} --num-gpus {num_gpus} options incremental_phase=base save_path=exp/s3dis/base_phase"
    run_command(cmd_base)
    
    # Phase 2: Incremental Training
    print("=== Starting Phase 2: Incremental Training (Classes 10-12) ===")
    base_ckpt = "exp/s3dis/base_phase/model/model_best.pth" # Assuming best model saved
    
    # Check if checkpoint exists
    if not os.path.exists(base_ckpt):
        # Fallback to last
        base_ckpt = "exp/s3dis/base_phase/model/model_last.pth"
        
    cmd_incre = f"python tools/train.py --config-file {config_file} --num-gpus {num_gpus} options incremental_phase=incremental base_ckpt_path={base_ckpt} save_path=exp/s3dis/incremental_phase"
    run_command(cmd_incre)
    
    print("=== Pipeline Complete ===")

if __name__ == "__main__":
    main()
