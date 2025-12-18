"""
Neural Network Model for Betazero Chess AI

CNN architecture with:
- Convolutional layers with residual connections
- Policy head: predicts probability distribution over 4096 possible moves
- Value head: predicts expected game outcome (-1 to 1)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional

from board_encoding import NUM_PLANES


class ResidualBlock(nn.Module):
    """
    Residual block with two convolutional layers.
    Uses batch normalization and ReLU activation.
    """
    
    def __init__(self, num_filters: int):
        super().__init__()
        self.conv1 = nn.Conv2d(num_filters, num_filters, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(num_filters)
        self.conv2 = nn.Conv2d(num_filters, num_filters, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(num_filters)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        x = x + residual  # Skip connection
        x = F.relu(x)
        return x


class ChessNet(nn.Module):
    """
    Betazero-style neural network for chess.
    
    Architecture:
    - Input: 19 planes of 8x8 board representation
    - Initial convolution: 19 -> num_filters channels
    - Residual blocks for feature extraction
    - Policy head: probability over 4096 moves
    - Value head: scalar value prediction (-1 to 1)
    """
    
    def __init__(
        self,
        num_filters: int = 128,
        num_residual_blocks: int = 4,
        input_planes: int = NUM_PLANES,
        num_moves: int = 4096
    ):
        """
        Initialize the chess neural network.
        
        Args:
            num_filters: Number of convolutional filters
            num_residual_blocks: Number of residual blocks
            input_planes: Number of input planes (default 19)
            num_moves: Number of possible moves (default 4096)
        """
        super().__init__()
        
        self.num_filters = num_filters
        self.num_moves = num_moves
        
        # Initial convolution
        self.conv_input = nn.Conv2d(input_planes, num_filters, kernel_size=3, padding=1)
        self.bn_input = nn.BatchNorm2d(num_filters)
        
        # Residual tower
        self.residual_blocks = nn.ModuleList([
            ResidualBlock(num_filters) for _ in range(num_residual_blocks)
        ])
        
        # Policy head
        self.policy_conv = nn.Conv2d(num_filters, 32, kernel_size=1)
        self.policy_bn = nn.BatchNorm2d(32)
        self.policy_fc = nn.Linear(32 * 8 * 8, num_moves)
        
        # Value head
        self.value_conv = nn.Conv2d(num_filters, 1, kernel_size=1)
        self.value_bn = nn.BatchNorm2d(1)
        self.value_fc1 = nn.Linear(8 * 8, 128)
        self.value_fc2 = nn.Linear(128, 1)
    
    def forward(
        self, 
        x: torch.Tensor, 
        legal_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through the network.
        
        Args:
            x: Input tensor of shape (batch, 19, 8, 8)
            legal_mask: Optional mask of legal moves (batch, 4096)
            
        Returns:
            policy: Log probabilities over moves (batch, 4096)
            value: Value prediction (batch, 1)
        """
        # Initial convolution
        x = F.relu(self.bn_input(self.conv_input(x)))
        
        # Residual tower
        for block in self.residual_blocks:
            x = block(x)
        
        # Policy head
        policy = F.relu(self.policy_bn(self.policy_conv(x)))
        policy = policy.view(-1, 32 * 8 * 8)
        policy = self.policy_fc(policy)
        
        # Apply legal move mask if provided
        if legal_mask is not None:
            # Set illegal moves to very negative value before softmax
            policy = policy.masked_fill(legal_mask == 0, -1e9)
        
        policy = F.log_softmax(policy, dim=1)
        
        # Value head
        value = F.relu(self.value_bn(self.value_conv(x)))
        value = value.view(-1, 8 * 8)
        value = F.relu(self.value_fc1(value))
        value = torch.tanh(self.value_fc2(value))
        
        return policy, value
    
    def predict(
        self, 
        board_tensor: np.ndarray, 
        legal_mask: Optional[np.ndarray] = None,
        device: str = 'cpu'
    ) -> Tuple[np.ndarray, float]:
        """
        Make a prediction for a single board position.
        
        Args:
            board_tensor: Board tensor of shape (19, 8, 8)
            legal_mask: Optional mask of legal moves (4096,)
            device: Device to run inference on
            
        Returns:
            policy: Probability distribution over moves (4096,)
            value: Value prediction scalar
        """
        self.eval()
        with torch.no_grad():
            x = torch.from_numpy(board_tensor).unsqueeze(0).to(device)
            mask = None
            if legal_mask is not None:
                mask = torch.from_numpy(legal_mask).unsqueeze(0).to(device)
            
            policy, value = self(x, mask)
            
            # Convert log probabilities to probabilities
            policy = torch.exp(policy).squeeze(0).cpu().numpy()
            value = value.squeeze().item()
            
        return policy, value
    
    def select_move(
        self, 
        board_tensor: np.ndarray, 
        legal_mask: np.ndarray,
        temperature: float = 1.0,
        device: str = 'cpu'
    ) -> Tuple[int, np.ndarray, float]:
        """
        Select a move based on the policy output.
        
        Args:
            board_tensor: Board tensor of shape (19, 8, 8)
            legal_mask: Mask of legal moves (4096,)
            temperature: Sampling temperature (0 = greedy, higher = more random)
            device: Device to run inference on
            
        Returns:
            move_idx: Selected move index
            policy: Full policy distribution
            value: Value prediction
        """
        policy, value = self.predict(board_tensor, legal_mask, device)
        
        if temperature == 0:
            # Greedy selection
            move_idx = np.argmax(policy * legal_mask)
        else:
            # Sample from distribution with temperature
            probs = policy * legal_mask
            probs = probs ** (1 / temperature)
            prob_sum = probs.sum()
            if prob_sum > 0:
                probs = probs / prob_sum
                # Ensure probabilities sum exactly to 1 for numpy
                probs = probs / probs.sum()
                move_idx = np.random.choice(len(probs), p=probs)
            else:
                # Fallback to random legal move
                legal_indices = np.where(legal_mask > 0)[0]
                move_idx = np.random.choice(legal_indices) if len(legal_indices) > 0 else 0
        
        return move_idx, policy, value


class ChessNetSmall(ChessNet):
    """
    Smaller version of ChessNet for faster training and inference.
    Good for initial experiments and testing.
    """
    
    def __init__(self):
        super().__init__(num_filters=64, num_residual_blocks=2)


class ChessNetLarge(ChessNet):
    """
    Larger version of ChessNet for better performance.
    Requires more compute and training time.
    """
    
    def __init__(self):
        super().__init__(num_filters=256, num_residual_blocks=8)


def create_model(size: str = 'medium', device: str = 'cpu') -> ChessNet:
    """
    Factory function to create a chess model.
    
    Args:
        size: Model size ('small', 'medium', 'large')
        device: Device to place model on
        
    Returns:
        ChessNet model
    """
    if size == 'small':
        model = ChessNetSmall()
    elif size == 'large':
        model = ChessNetLarge()
    else:  # medium
        model = ChessNet()
    
    return model.to(device)


def save_model(model: ChessNet, filepath: str):
    """Save model weights to file."""
    torch.save({
        'model_state_dict': model.state_dict(),
        'num_filters': model.num_filters,
        'num_residual_blocks': len(model.residual_blocks),
    }, filepath)
    print(f"Model saved to {filepath}")


def load_model(filepath: str, device: str = 'cpu') -> ChessNet:
    """Load model weights from file."""
    checkpoint = torch.load(filepath, map_location=device)
    
    model = ChessNet(
        num_filters=checkpoint['num_filters'],
        num_residual_blocks=checkpoint['num_residual_blocks']
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    
    print(f"Model loaded from {filepath}")
    return model


if __name__ == "__main__":
    # Test the model
    print("Testing ChessNet...")
    
    model = ChessNet()
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Test forward pass
    batch_size = 4
    x = torch.randn(batch_size, NUM_PLANES, 8, 8)
    mask = torch.ones(batch_size, 4096)
    mask[:, 1000:] = 0  # Simulate some illegal moves
    
    policy, value = model(x, mask)
    print(f"Policy shape: {policy.shape}")
    print(f"Value shape: {value.shape}")
    print(f"Policy sum (should be ~1): {torch.exp(policy).sum(dim=1)}")
    print(f"Value range: [{value.min():.3f}, {value.max():.3f}]")
    
    # Test single prediction
    import numpy as np
    board_tensor = np.random.randn(NUM_PLANES, 8, 8).astype(np.float32)
    legal_mask = np.zeros(4096, dtype=np.float32)
    legal_mask[:20] = 1  # 20 legal moves
    
    policy, value = model.predict(board_tensor, legal_mask)
    print(f"\nSingle prediction:")
    print(f"Policy shape: {policy.shape}")
    print(f"Value: {value:.3f}")
    print(f"Top 5 moves: {np.argsort(policy)[-5:]}")
