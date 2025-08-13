# XTTS Distillation Training

This directory contains a modified training script that implements **model distillation** for XTTS v2. The student model (smaller) learns from a teacher model (larger, better performing) to improve its performance while maintaining a smaller size.

## What is Model Distillation?

Model distillation is a technique where a smaller "student" model learns from a larger "teacher" model. The student model is trained to:
1. Match the teacher's predictions (knowledge distillation)
2. Still perform well on the original task (ground truth labels)

This often results in a smaller model that performs better than training from scratch.

## Files

- `train_gpt_xtts.py` - Modified training script with distillation support
- `run_distillation.py` - Helper script to configure and run distillation training
- `README_distillation.md` - This file

## Prerequisites

1. **Teacher Model**: You need a trained XTTS model (typically `best_model.pth`) that performs well
2. **Dataset**: LJSpeech dataset (or your custom dataset)
3. **Dependencies**: Same as regular XTTS training

## Quick Start

### 1. Prepare Your Teacher Model

Make sure you have a well-trained XTTS model (e.g., `best_model.pth`) that you want to use as the teacher.

### 2. Configure Distillation Training

Use the helper script to configure your training:

```bash
python run_distillation.py --teacher-model /path/to/best_model.pth
```

Or with custom parameters:

```bash
python run_distillation.py \
    --teacher-model /path/to/best_model.pth \
    --temperature 4.0 \
    --alpha 0.7 \
    --batch-size 3 \
    --learning-rate 5e-6
```

### 3. Start Training

```bash
python train_gpt_xtts.py
```

## Configuration Parameters

### Distillation Parameters

- **`DISTILLATION_ENABLED`**: Enable/disable distillation (default: `True`)
- **`TEACHER_MODEL_PATH`**: Path to the teacher model (default: `"./run/training/best_model.pth"`)
- **`DISTILLATION_TEMPERATURE`**: Temperature for distillation (default: `4.0`)
  - Higher values (4-8) give softer teacher predictions
  - Lower values (1-2) give sharper predictions
- **`DISTILLATION_ALPHA`**: Weight for distillation vs original loss (default: `0.7`)
  - `0.7` = 70% distillation loss, 30% original loss
  - `0.9` = 90% distillation loss, 10% original loss
- **`DISTILLATION_LOSS_WEIGHT`**: Overall weight for distillation loss (default: `1.0`)

### Training Parameters

- **`BATCH_SIZE`**: Batch size for training (default: `3`)
- **`GRAD_ACUMM_STEPS`**: Gradient accumulation steps (default: `84`)
- **`lr`**: Learning rate (default: `5e-06`)

## How It Works

### 1. Teacher Model Loading

The script loads your teacher model (`best_model.pth`) and keeps it in evaluation mode. The teacher model is used to generate "soft" predictions that the student learns from.

### 2. Distillation Loss

For each training step:

1. **Student Forward Pass**: The student model processes the input and computes logits
2. **Teacher Forward Pass**: The teacher model processes the same input (no gradients)
3. **Distillation Loss**: KL divergence between student and teacher logits (with temperature scaling)
4. **Combined Loss**: `α × distillation_loss + (1-α) × original_loss`

### 3. Temperature Scaling

Temperature scaling makes the teacher's predictions "softer":

```
softmax(logits / temperature)
```

- Higher temperature → softer probabilities → easier for student to learn
- Lower temperature → sharper probabilities → harder for student to learn

## Monitoring Training

During training, you'll see these loss components:

- `loss_text_ce`: Original text cross-entropy loss
- `loss_mel_ce`: Original mel cross-entropy loss  
- `distillation_loss`: Knowledge distillation loss
- `loss`: Combined total loss

## Tips for Best Results

### 1. Teacher Model Quality
- Use the best performing model as teacher
- Ensure teacher model is well-trained and stable

### 2. Temperature Tuning
- Start with temperature = 4.0
- Try higher values (6-8) if student struggles to learn
- Try lower values (2-3) if you want sharper predictions

### 3. Alpha Tuning
- Start with alpha = 0.7
- Increase to 0.8-0.9 for more distillation focus
- Decrease to 0.5-0.6 if student performance degrades

### 4. Learning Rate
- Use a lower learning rate than regular training (5e-6 to 1e-5)
- The student needs to learn from both teacher and ground truth

### 5. Training Duration
- Distillation training may need fewer epochs
- Monitor both distillation and original losses
- Stop when distillation loss plateaus

## Troubleshooting

### Teacher Model Not Found
```
> Warning: Teacher model not found at ./run/training/best_model.pth. Distillation disabled.
```
**Solution**: Check the path to your teacher model and update `TEACHER_MODEL_PATH`

### Memory Issues
**Solution**: 
- Reduce batch size
- Reduce gradient accumulation steps
- Use gradient checkpointing

### Poor Student Performance
**Solutions**:
- Increase temperature (softer teacher predictions)
- Decrease alpha (more focus on ground truth)
- Lower learning rate
- Check teacher model quality

### High Distillation Loss
**Solutions**:
- Increase temperature
- Lower learning rate
- Check if teacher and student architectures are compatible

## Example Configuration

For a typical distillation setup:

```python
# Distillation Parameters
DISTILLATION_ENABLED = True
TEACHER_MODEL_PATH = "./run/training/best_model.pth"
DISTILLATION_TEMPERATURE = 4.0
DISTILLATION_ALPHA = 0.7
DISTILLATION_LOSS_WEIGHT = 1.0

# Training Parameters  
BATCH_SIZE = 3
GRAD_ACUMM_STEPS = 84
lr = 5e-06
```

## Expected Results

With proper distillation training, you should see:

1. **Smaller Model Size**: Student model is typically smaller than teacher
2. **Better Performance**: Student performs better than training from scratch
3. **Faster Training**: May converge faster than regular training
4. **Balanced Losses**: Both distillation and original losses decrease

The student model should achieve performance close to the teacher while being more efficient for inference. 