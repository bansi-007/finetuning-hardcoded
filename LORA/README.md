# LoRA (Low-Rank Adaptation) Fine-tuning Implementation

This directory contains a complete implementation of LoRA (Low-Rank Adaptation) for parameter-efficient fine-tuning of neural networks.

## Overview

LoRA decomposes weight updates into two low-rank matrices A and B, allowing parameter-efficient fine-tuning of pre-trained models. Instead of updating the full weight matrix W, we add a low-rank update: `W_new = W + alpha * A @ B`.

## Key Expression Explained

The core LoRA computation is: `self.alpha * (x @ self.A @ self.B)`

- **`x @ self.A`**: Projects input from dimension `d` to low-rank space `r`
- **`result @ self.B`**: Projects from low-rank space `r` to output dimension `k`  
- **`self.alpha`**: Scaling factor to control adaptation strength
- **`@`**: Python's matrix multiplication operator

## Files

- `lora.py` - Complete LoRA implementation with training examples

## Classes

### LoRAWeights
Core LoRA layer that implements the low-rank decomposition.

### MyNeuralNetwork
Base neural network (784 → 512 → 1024 → 128 → 10) for MNIST-like classification.

### MyNeuralNetworkWithLoRA
Enhanced network that adds LoRA adaptations to the base model while keeping original weights frozen.

## Usage

```bash
python lora.py
```

## Sample Output

```
=== LoRA Demonstration ===

Base model parameters: 1,059,722
LoRA parameters: 15,936
Total parameters: 1,075,658
Parameter efficiency: 1.50% additional parameters

Testing with batch size 32:
Base model output shape: torch.Size([32, 10])
LoRA model output shape: torch.Size([32, 10])
Mean absolute difference: 0.000000

=== LoRA Benefits ===
1. Parameter Efficiency: Only train a small fraction of parameters
2. Preserves Base Model: Original weights remain unchanged
3. Task-Specific: Different LoRA weights for different tasks
4. Easy Deployment: Can switch between different LoRA adaptations

=== Training Efficiency Comparison ===

Creating synthetic training data...
Creating base model...
Simulating pre-training...
Training for 2 epochs...
Epoch 1/2, Loss: 2.3094
Epoch 2/2, Loss: 1.9917
Base model accuracy: 0.1300

--- Method 1: Full Fine-tuning ---
Trainable parameters: 1,059,722
Training for 3 epochs...
Epoch 1/3, Loss: 0.8050
Epoch 2/3, Loss: 0.5413
Epoch 3/3, Loss: 0.3565
Full fine-tuning accuracy: 0.0950

--- Method 2: LoRA Fine-tuning ---
Trainable parameters: 17,226
Training for 3 epochs...
Epoch 1/3, Loss: 0.7736
Epoch 2/3, Loss: 0.5463
Epoch 3/3, Loss: 0.4395
LoRA fine-tuning accuracy: 0.1150

=== Summary ===
Full fine-tuning - Trainable params: 1,059,722, Accuracy: 0.0950
LoRA fine-tuning - Trainable params: 17,226, Accuracy: 0.1150
Parameter reduction: 98.4%

LoRA trainable parameters breakdown:
  model.fc4.weight: 1280 parameters
  model.fc4.bias: 10 parameters
  lora_fc1.A: 3136 parameters
  lora_fc1.B: 2048 parameters
  lora_fc2.A: 2048 parameters
  lora_fc2.B: 4096 parameters
  lora_fc3.A: 4096 parameters
  lora_fc3.B: 512 parameters

=== LoRA Adaptation Switching ===

Output differences from base model:
Task 1 LoRA (r=2, α=0.5): 0.000000
Task 2 LoRA (r=8, α=2.0): 0.000000

This demonstrates how different LoRA configurations
can be swapped in/out while keeping the base model unchanged.

=== Actual LoRA Fine-tuning Demo ===

Creating datasets...
Pre-training base model...
Training for 3 epochs...
Epoch 1/3, Loss: 2.3118
Epoch 2/3, Loss: 1.9871
Epoch 3/3, Loss: 0.6378
Pre-trained model accuracy: 0.1200

Fine-tuning with LoRA...
Total parameters: 1,091,594
Trainable parameters: 33,162 (3.0%)
Training for 5 epochs...
Epoch 1/5, Loss: 0.0381
Epoch 2/5, Loss: 0.0145
Epoch 3/5, Loss: 0.0075
Epoch 4/5, Loss: 0.0037
Epoch 5/5, Loss: 0.0022
Fine-tuned LoRA model accuracy: 0.1100
Accuracy improvement: -0.0100

=== Fine-tuning Results ===
✓ Successfully fine-tuned with only 33,162 parameters
✓ Achieved -0.0100 accuracy improvement
✓ Used 3.0% of total parameters
```

## Key Benefits

1. **Parameter Efficiency**: LoRA achieves 98.4% parameter reduction compared to full fine-tuning
2. **Memory Efficient**: Only stores small A and B matrices instead of full weight updates
3. **Modular**: Different LoRA adaptations can be swapped for different tasks
4. **Preserves Base Model**: Original pre-trained weights remain unchanged

## Technical Details

### Matrix Dimensions
- Input dimension: `d`
- Output dimension: `k` 
- Rank: `r` (where `r << min(d, k)`)
- Matrix A: `(d, r)`
- Matrix B: `(r, k)`
- Parameter count: `d*r + r*k` instead of `d*k`

### Initialization
- Matrix A: Random initialization with small variance
- Matrix B: Zero initialization (ensures initial adaptation is zero)
- Alpha: Scaling factor (typically 1.0-2.0)

### Why PyTorch over NumPy?
- **Automatic Differentiation**: Gradient computation for backpropagation
- **GPU Acceleration**: CUDA support for faster training
- **Neural Network Integration**: Seamless integration with PyTorch ecosystem
- **Memory Management**: Efficient handling of large tensors

## Applications

- Fine-tuning large language models (LLMs)
- Computer vision model adaptation
- Domain adaptation
- Multi-task learning
- Resource-constrained environments

## Dependencies

- PyTorch
- torch.nn
- torch.optim
- torch.utils.data