#!/usr/bin/env python3
"""
Script to run XTTS distillation training.
This script helps you set up and run the distillation training where a smaller student model
learns from a larger teacher model (best_model.pth).
"""

import os
import argparse
import torch

def check_teacher_model(teacher_path):
    """Check if teacher model exists and is valid"""
    if not os.path.exists(teacher_path):
        print(f"❌ Teacher model not found at: {teacher_path}")
        return False
    
    try:
        checkpoint = torch.load(teacher_path, map_location=torch.device("cpu"))
        print(f"✅ Teacher model loaded successfully from: {teacher_path}")
        print(f"   Model size: {os.path.getsize(teacher_path) / (1024*1024):.2f} MB")
        return True
    except Exception as e:
        print(f"❌ Error loading teacher model: {e}")
        return False

def main():
    parser = argparse.ArgumentParser(description="Run XTTS distillation training")
    parser.add_argument(
        "--teacher-model", 
        type=str, 
        default="./run/training/best_model.pth",
        help="Path to the teacher model (best_model.pth)"
    )
    parser.add_argument(
        "--temperature", 
        type=float, 
        default=4.0,
        help="Temperature for distillation (higher = softer probabilities)"
    )
    parser.add_argument(
        "--alpha", 
        type=float, 
        default=0.7,
        help="Weight for distillation loss vs original loss (0.7 = 70%% distillation, 30%% original)"
    )
    parser.add_argument(
        "--batch-size", 
        type=int, 
        default=3,
        help="Batch size for training"
    )
    parser.add_argument(
        "--grad-accum-steps", 
        type=int, 
        default=84,
        help="Gradient accumulation steps"
    )
    parser.add_argument(
        "--learning-rate", 
        type=float, 
        default=5e-6,
        help="Learning rate for training"
    )
    
    args = parser.parse_args()
    
    print("🚀 XTTS Distillation Training Setup")
    print("=" * 50)
    
    # Check teacher model
    if not check_teacher_model(args.teacher_model):
        print("\n❌ Please provide a valid teacher model path.")
        print("   You can specify it with: --teacher-model /path/to/best_model.pth")
        return
    
    # Update the training script with the provided parameters
    print("\n📝 Updating training configuration...")
    
    # Read the current training script
    script_path = "train_gpt_xtts.py"
    with open(script_path, 'r') as f:
        content = f.read()
    
    # Update the configuration parameters
    content = content.replace(
        'TEACHER_MODEL_PATH = "./run/training/best_model.pth"',
        f'TEACHER_MODEL_PATH = "{args.teacher_model}"'
    )
    content = content.replace(
        'DISTILLATION_TEMPERATURE = 4.0',
        f'DISTILLATION_TEMPERATURE = {args.temperature}'
    )
    content = content.replace(
        'DISTILLATION_ALPHA = 0.7',
        f'DISTILLATION_ALPHA = {args.alpha}'
    )
    content = content.replace(
        'BATCH_SIZE = 3',
        f'BATCH_SIZE = {args.batch_size}'
    )
    content = content.replace(
        'GRAD_ACUMM_STEPS = 84',
        f'GRAD_ACUMM_STEPS = {args.grad_accum_steps}'
    )
    content = content.replace(
        'lr=5e-06,  # learning rate',
        f'lr={args.learning_rate},  # learning rate'
    )
    
    # Write the updated script
    with open(script_path, 'w') as f:
        f.write(content)
    
    print("✅ Training script updated with your configuration!")
    
    # Display configuration summary
    print("\n📊 Configuration Summary:")
    print(f"   Teacher Model: {args.teacher_model}")
    print(f"   Distillation Temperature: {args.temperature}")
    print(f"   Distillation Alpha: {args.alpha}")
    print(f"   Batch Size: {args.batch_size}")
    print(f"   Gradient Accumulation Steps: {args.grad_accum_steps}")
    print(f"   Learning Rate: {args.learning_rate}")
    
    print("\n🎯 Ready to start training!")
    print("   Run: python train_gpt_xtts.py")
    print("\n💡 Tips:")
    print("   - Monitor the distillation loss in the logs")
    print("   - The student model will learn from both ground truth and teacher predictions")
    print("   - Adjust temperature and alpha based on your needs")
    print("   - Higher temperature (4-8) gives softer teacher predictions")
    print("   - Higher alpha (0.7-0.9) gives more weight to distillation")

if __name__ == "__main__":
    main() 