import torch
from torch import nn
import torch.nn.functional as F

class LoRAWeights(torch.nn.Module):
    """
    Low-Rank Adaptation (LoRA) layer implementation.
    
    LoRA decomposes weight updates into two low-rank matrices A and B,
    allowing parameter-efficient fine-tuning of pre-trained models.
    
    The key insight: instead of updating the full weight matrix W,
    we add a low-rank update: W_new = W + alpha * A @ B
    
    Args:
        d (int): Input dimension
        k (int): Output dimension
        r (int): Rank of the decomposition (r << min(d, k) for efficiency)
        alpha (float): Scaling factor for the LoRA adaptation
    """
    
    def __init__(self, d, k, r, alpha):
        super(LoRAWeights, self).__init__()
        
        # Matrix A: (d, r) - projects input to low-rank space
        # Initialized with random values to break symmetry
        self.A = torch.nn.Parameter(torch.randn(d, r) * 0.1)
        
        # Matrix B: (r, k) - projects from low-rank space to output
        # Initialized with zeros so initial adaptation is zero
        self.B = torch.nn.Parameter(torch.zeros(r, k))
        
        # Scaling factor to control adaptation strength
        self.alpha = alpha
        
        # Store dimensions for reference
        self.r = r
        self.d = d
        self.k = k

    def forward(self, x):
        """
        Forward pass: computes alpha * (x @ A @ B)
        
        Matrix multiplication chain:
        1. x @ self.A: (batch_size, d) @ (d, r) = (batch_size, r)
        2. result @ self.B: (batch_size, r) @ (r, k) = (batch_size, k)
        3. Scale by alpha
        
        Args:
            x: Input tensor of shape (batch_size, d)
            
        Returns:
            Output tensor of shape (batch_size, k)
        """
        # The @ operator performs matrix multiplication
        # This is equivalent to: self.alpha * torch.matmul(torch.matmul(x, self.A), self.B)
        adaptation = self.alpha * (x @ self.A @ self.B)
        return adaptation
    
    def get_parameter_count(self):
        """Returns the number of trainable parameters in this LoRA layer."""
        return self.d * self.r + self.r * self.k


class MyNeuralNetwork(nn.Module):
    """
    Base neural network for MNIST classification.
    
    Architecture: 784 -> 512 -> 1024 -> 128 -> 10
    This represents a typical fully-connected network that we want to adapt using LoRA.
    """
    
    def __init__(self):
        super(MyNeuralNetwork, self).__init__()
        
        # Fully connected layers
        self.fc1 = nn.Linear(28*28, 512)    # Input layer: 784 -> 512
        self.fc2 = nn.Linear(512, 1024)     # Hidden layer: 512 -> 1024
        self.fc3 = nn.Linear(1024, 128)     # Hidden layer: 1024 -> 128
        self.fc4 = nn.Linear(128, 10)       # Output layer: 128 -> 10 (classes)

    def forward(self, x):
        """Forward pass through the base network."""
        x = x.view(-1, 28*28)  # Flatten MNIST images: (batch, 28, 28) -> (batch, 784)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = torch.relu(self.fc3(x))
        x = self.fc4(x)  # No activation on final layer (logits)
        return x


class MyNeuralNetworkWithLoRA(nn.Module):
    """
    Neural network enhanced with LoRA adaptation layers.
    
    This demonstrates how to add LoRA to an existing pre-trained model
    without modifying the original weights. Only the LoRA parameters
    are trained during fine-tuning.
    
    Args:
        model: Pre-trained base model to adapt
        r: Rank for LoRA decomposition (lower = more parameter efficient)
        alpha: Scaling factor for LoRA adaptations
        freeze_base: Whether to freeze the base model parameters
    """
    
    def __init__(self, model, r=4, alpha=1.0, freeze_base=True):
        super(MyNeuralNetworkWithLoRA, self).__init__()
        
        # Store the base model
        self.model = model
        
        # Freeze base model parameters if requested
        if freeze_base:
            for param in self.model.parameters():
                param.requires_grad = False
        
        # Create LoRA adaptation layers for each linear layer
        # Note: We don't add LoRA to the final classification layer (fc4)
        # as it's often better to fine-tune it directly
        self.lora_fc1 = LoRAWeights(
            d=model.fc1.in_features,   # 784
            k=model.fc1.out_features,  # 512
            r=r,
            alpha=alpha
        )
        
        self.lora_fc2 = LoRAWeights(
            d=model.fc2.in_features,   # 512
            k=model.fc2.out_features,  # 1024
            r=r,
            alpha=alpha
        )
        
        self.lora_fc3 = LoRAWeights(
            d=model.fc3.in_features,   # 1024
            k=model.fc3.out_features,  # 128
            r=r,
            alpha=alpha
        )
        
        # Keep the final layer trainable for classification
        self.fc4 = model.fc4
        if freeze_base:
            for param in self.fc4.parameters():
                param.requires_grad = True
    
    def forward(self, x):
        """
        Forward pass with LoRA adaptations.
        
        For each layer: output = base_layer(x) + lora_adaptation(x)
        This preserves the original model behavior while adding learned adaptations.
        """
        x = x.view(-1, 28*28)  # Flatten input
        
        # Layer 1: Base + LoRA adaptation
        x1_base = self.model.fc1(x)
        x1_lora = self.lora_fc1(x)
        x = torch.relu(x1_base + x1_lora)
        
        # Layer 2: Base + LoRA adaptation
        x2_base = self.model.fc2(x)
        x2_lora = self.lora_fc2(x)
        x = torch.relu(x2_base + x2_lora)
        
        # Layer 3: Base + LoRA adaptation
        x3_base = self.model.fc3(x)
        x3_lora = self.lora_fc3(x)
        x = torch.relu(x3_base + x3_lora)
        
        # Final layer (trainable)
        x = self.fc4(x)
        return x
    
    def get_lora_parameter_count(self):
        """Returns total number of LoRA parameters."""
        return (self.lora_fc1.get_parameter_count() +
                self.lora_fc2.get_parameter_count() +
                self.lora_fc3.get_parameter_count())
    
    def get_total_parameter_count(self):
        """Returns total number of parameters in the model."""
        return sum(p.numel() for p in self.parameters())


def demonstrate_lora():
    """
    Demonstration of LoRA usage with parameter efficiency comparison.
    """
    print("=== LoRA Demonstration ===\n")
    
    # Create base model
    base_model = MyNeuralNetwork()
    base_params = sum(p.numel() for p in base_model.parameters())
    print(f"Base model parameters: {base_params:,}")
    
    # Create LoRA-enhanced model
    lora_model = MyNeuralNetworkWithLoRA(base_model, r=4, alpha=1.0)
    lora_params = lora_model.get_lora_parameter_count()
    total_params = lora_model.get_total_parameter_count()
    
    print(f"LoRA parameters: {lora_params:,}")
    print(f"Total parameters: {total_params:,}")
    print(f"Parameter efficiency: {lora_params/base_params*100:.2f}% additional parameters")
    
    # Test with dummy data
    batch_size = 32
    dummy_input = torch.randn(batch_size, 28, 28)
    
    print(f"\nTesting with batch size {batch_size}:")
    
    # Base model output
    base_output = base_model(dummy_input)
    print(f"Base model output shape: {base_output.shape}")
    
    # LoRA model output
    lora_output = lora_model(dummy_input)
    print(f"LoRA model output shape: {lora_output.shape}")
    
    # Show that outputs are different (LoRA adds adaptations)
    diff = torch.mean(torch.abs(base_output - lora_output))
    print(f"Mean absolute difference: {diff:.6f}")
    
    print("\n=== LoRA Benefits ===")
    print("1. Parameter Efficiency: Only train a small fraction of parameters")
    print("2. Preserves Base Model: Original weights remain unchanged")
    print("3. Task-Specific: Different LoRA weights for different tasks")
    print("4. Easy Deployment: Can switch between different LoRA adaptations")


def create_synthetic_data(num_samples=1000):
    """
    Create synthetic MNIST-like data for demonstration.
    In practice, you'd use real MNIST data with torchvision.datasets.MNIST
    """
    # Generate random 28x28 images
    X = torch.randn(num_samples, 28, 28)
    # Generate random labels (0-9)
    y = torch.randint(0, 10, (num_samples,))
    return X, y


def train_model(model, train_data, epochs=5, lr=0.001):
    """
    Train a model with the given data.
    
    Args:
        model: PyTorch model to train
        train_data: Tuple of (X, y) training data
        epochs: Number of training epochs
        lr: Learning rate
        
    Returns:
        List of losses during training
    """
    X_train, y_train = train_data
    
    # Setup training
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    # Create data loader
    dataset = torch.utils.data.TensorDataset(X_train, y_train)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)
    
    model.train()
    losses = []
    
    print(f"Training for {epochs} epochs...")
    for epoch in range(epochs):
        epoch_loss = 0.0
        num_batches = 0
        
        for batch_X, batch_y in dataloader:
            # Forward pass
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            num_batches += 1
        
        avg_loss = epoch_loss / num_batches
        losses.append(avg_loss)
        print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")
    
    return losses


def evaluate_model(model, test_data):
    """
    Evaluate model accuracy on test data.
    
    Args:
        model: PyTorch model to evaluate
        test_data: Tuple of (X, y) test data
        
    Returns:
        Accuracy as a float between 0 and 1
    """
    X_test, y_test = test_data
    
    model.eval()
    with torch.no_grad():
        outputs = model(X_test)
        predictions = torch.argmax(outputs, dim=1)
        accuracy = (predictions == y_test).float().mean().item()
    
    return accuracy


def compare_training_efficiency():
    """
    Compare training efficiency between full fine-tuning and LoRA fine-tuning.
    """
    print("\n=== Training Efficiency Comparison ===\n")
    
    # Create synthetic data
    print("Creating synthetic training data...")
    X_train, y_train = create_synthetic_data(1000)
    X_test, y_test = create_synthetic_data(200)
    
    # Create base model (pretrained)
    print("Creating base model...")
    base_model = MyNeuralNetwork()
    
    # Simulate pre-training by training briefly on the data
    print("Simulating pre-training...")
    train_model(base_model, (X_train, y_train), epochs=2, lr=0.001)
    base_accuracy = evaluate_model(base_model, (X_test, y_test))
    print(f"Base model accuracy: {base_accuracy:.4f}")
    
    # Method 1: Full fine-tuning (train all parameters)
    print("\n--- Method 1: Full Fine-tuning ---")
    full_finetune_model = MyNeuralNetwork()
    full_finetune_model.load_state_dict(base_model.state_dict())  # Copy weights
    
    trainable_params_full = sum(p.numel() for p in full_finetune_model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {trainable_params_full:,}")
    
    full_losses = train_model(full_finetune_model, (X_train, y_train), epochs=3, lr=0.0001)
    full_accuracy = evaluate_model(full_finetune_model, (X_test, y_test))
    print(f"Full fine-tuning accuracy: {full_accuracy:.4f}")
    
    # Method 2: LoRA fine-tuning (train only LoRA parameters)
    print("\n--- Method 2: LoRA Fine-tuning ---")
    lora_model = MyNeuralNetworkWithLoRA(base_model, r=4, alpha=1.0, freeze_base=True)
    
    trainable_params_lora = sum(p.numel() for p in lora_model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {trainable_params_lora:,}")
    
    lora_losses = train_model(lora_model, (X_train, y_train), epochs=3, lr=0.001)
    lora_accuracy = evaluate_model(lora_model, (X_test, y_test))
    print(f"LoRA fine-tuning accuracy: {lora_accuracy:.4f}")
    
    # Summary
    print("\n=== Summary ===")
    print(f"Full fine-tuning - Trainable params: {trainable_params_full:,}, Accuracy: {full_accuracy:.4f}")
    print(f"LoRA fine-tuning - Trainable params: {trainable_params_lora:,}, Accuracy: {lora_accuracy:.4f}")
    print(f"Parameter reduction: {(1 - trainable_params_lora/trainable_params_full)*100:.1f}%")
    
    # Show which parameters are actually being trained in LoRA
    print(f"\nLoRA trainable parameters breakdown:")
    for name, param in lora_model.named_parameters():
        if param.requires_grad:
            print(f"  {name}: {param.numel()} parameters")


def demonstrate_lora_switching():
    """
    Demonstrate how to switch between different LoRA adaptations.
    """
    print("\n=== LoRA Adaptation Switching ===\n")
    
    # Create base model
    base_model = MyNeuralNetwork()
    
    # Create two different LoRA adaptations
    lora_task1 = MyNeuralNetworkWithLoRA(base_model, r=2, alpha=0.5)
    lora_task2 = MyNeuralNetworkWithLoRA(base_model, r=8, alpha=2.0)
    
    # Test input
    test_input = torch.randn(1, 28, 28)
    
    # Get outputs from different models
    base_output = base_model(test_input)
    task1_output = lora_task1(test_input)
    task2_output = lora_task2(test_input)
    
    print("Output differences from base model:")
    print(f"Task 1 LoRA (r=2, α=0.5): {torch.mean(torch.abs(task1_output - base_output)):.6f}")
    print(f"Task 2 LoRA (r=8, α=2.0): {torch.mean(torch.abs(task2_output - base_output)):.6f}")
    
    print("\nThis demonstrates how different LoRA configurations")
    print("can be swapped in/out while keeping the base model unchanged.")


def demonstrate_actual_finetuning():
    """
    Demonstrate actual fine-tuning with LoRA on a classification task.
    """
    print("\n=== Actual LoRA Fine-tuning Demo ===\n")
    
    # Create training and test data
    print("Creating datasets...")
    X_train, y_train = create_synthetic_data(800)
    X_test, y_test = create_synthetic_data(200)
    
    # Create and pre-train base model
    print("Pre-training base model...")
    base_model = MyNeuralNetwork()
    pretrain_losses = train_model(base_model, (X_train, y_train), epochs=3, lr=0.001)
    
    # Evaluate pre-trained model
    pretrain_accuracy = evaluate_model(base_model, (X_test, y_test))
    print(f"Pre-trained model accuracy: {pretrain_accuracy:.4f}")
    
    # Create LoRA model and fine-tune
    print("\nFine-tuning with LoRA...")
    lora_model = MyNeuralNetworkWithLoRA(base_model, r=8, alpha=2.0, freeze_base=True)
    
    # Show parameter counts
    total_params = sum(p.numel() for p in lora_model.parameters())
    trainable_params = sum(p.numel() for p in lora_model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,} ({trainable_params/total_params*100:.1f}%)")
    
    # Fine-tune the LoRA model
    finetune_losses = train_model(lora_model, (X_train, y_train), epochs=5, lr=0.001)
    
    # Evaluate fine-tuned model
    finetune_accuracy = evaluate_model(lora_model, (X_test, y_test))
    print(f"Fine-tuned LoRA model accuracy: {finetune_accuracy:.4f}")
    
    # Show improvement
    improvement = finetune_accuracy - pretrain_accuracy
    print(f"Accuracy improvement: {improvement:+.4f}")
    
    print(f"\n=== Fine-tuning Results ===")
    print(f"✓ Successfully fine-tuned with only {trainable_params:,} parameters")
    print(f"✓ Achieved {improvement:+.4f} accuracy improvement")
    print(f"✓ Used {trainable_params/total_params*100:.1f}% of total parameters")


if __name__ == "__main__":
    # Run all demonstrations
    demonstrate_lora()
    compare_training_efficiency()
    demonstrate_lora_switching()
    demonstrate_actual_finetuning()