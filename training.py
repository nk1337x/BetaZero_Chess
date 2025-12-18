"""
Training Module for Betazero Chess AI

Implements:
- Supervised learning from PGN games
- Training loop with logging and checkpointing
- Learning rate scheduling
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
from typing import Optional, Tuple, Dict
import json
import os

from chess_model import ChessNet, save_model, load_model
from pgn_parser import ChessDataset, parse_pgn_file, PGNStreamParser
from board_encoding import NUM_PLANES


class ChessTrainer:
    """
    Trainer class for the chess neural network.
    Handles supervised learning from game data.
    """
    
    def __init__(
        self,
        model: ChessNet,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
        learning_rate: float = 0.001,
        weight_decay: float = 1e-4,
        policy_loss_weight: float = 1.0,
        value_loss_weight: float = 1.0
    ):
        """
        Initialize the trainer.
        
        Args:
            model: ChessNet model to train
            device: Device to train on
            learning_rate: Initial learning rate
            weight_decay: L2 regularization
            policy_loss_weight: Weight for policy loss
            value_loss_weight: Weight for value loss
        """
        self.model = model.to(device)
        self.device = device
        self.policy_loss_weight = policy_loss_weight
        self.value_loss_weight = value_loss_weight
        
        # Optimizer
        self.optimizer = optim.Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=3
        )
        
        # Loss functions
        self.policy_criterion = nn.NLLLoss()  # For log probabilities
        self.value_criterion = nn.MSELoss()
        
        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'policy_loss': [],
            'value_loss': [],
            'policy_accuracy': [],
            'learning_rate': []
        }
    
    def train_step(
        self,
        positions: torch.Tensor,
        moves: torch.Tensor,
        values: torch.Tensor,
        legal_masks: torch.Tensor
    ) -> Tuple[float, float, float, float]:
        """
        Perform a single training step.
        
        Args:
            positions: Batch of board positions (B, 19, 8, 8)
            moves: Batch of target moves (B,)
            values: Batch of target values (B,)
            legal_masks: Batch of legal move masks (B, 4096)
            
        Returns:
            total_loss, policy_loss, value_loss, policy_accuracy
        """
        self.model.train()
        self.optimizer.zero_grad()
        
        # Forward pass
        policy, value = self.model(positions, legal_masks)
        
        # Calculate losses
        policy_loss = self.policy_criterion(policy, moves)
        value_loss = self.value_criterion(value.squeeze(), values)
        
        total_loss = (
            self.policy_loss_weight * policy_loss +
            self.value_loss_weight * value_loss
        )
        
        # Backward pass
        total_loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        
        self.optimizer.step()
        
        # Calculate policy accuracy
        with torch.no_grad():
            predicted_moves = policy.argmax(dim=1)
            accuracy = (predicted_moves == moves).float().mean().item()
        
        return (
            total_loss.item(),
            policy_loss.item(),
            value_loss.item(),
            accuracy
        )
    
    def validate(
        self,
        val_loader: DataLoader
    ) -> Tuple[float, float, float, float]:
        """
        Validate the model on a validation set.
        
        Args:
            val_loader: Validation data loader
            
        Returns:
            avg_loss, avg_policy_loss, avg_value_loss, avg_accuracy
        """
        self.model.eval()
        
        total_loss = 0
        total_policy_loss = 0
        total_value_loss = 0
        total_accuracy = 0
        n_batches = 0
        
        with torch.no_grad():
            for batch in val_loader:
                positions, moves, values, legal_masks = batch
                positions = positions.to(self.device)
                moves = moves.to(self.device)
                values = values.to(self.device)
                legal_masks = legal_masks.to(self.device)
                
                policy, value = self.model(positions, legal_masks)
                
                policy_loss = self.policy_criterion(policy, moves)
                value_loss = self.value_criterion(value.squeeze(), values)
                loss = (
                    self.policy_loss_weight * policy_loss +
                    self.value_loss_weight * value_loss
                )
                
                predicted_moves = policy.argmax(dim=1)
                accuracy = (predicted_moves == moves).float().mean().item()
                
                total_loss += loss.item()
                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_accuracy += accuracy
                n_batches += 1
        
        return (
            total_loss / n_batches,
            total_policy_loss / n_batches,
            total_value_loss / n_batches,
            total_accuracy / n_batches
        )
    
    def train_epoch(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None
    ) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Args:
            train_loader: Training data loader
            val_loader: Optional validation data loader
            
        Returns:
            Dictionary of metrics
        """
        total_loss = 0
        total_policy_loss = 0
        total_value_loss = 0
        total_accuracy = 0
        n_batches = 0
        
        pbar = tqdm(train_loader, desc="Training")
        for batch in pbar:
            positions, moves, values, legal_masks = batch
            positions = positions.to(self.device)
            moves = moves.to(self.device)
            values = values.to(self.device)
            legal_masks = legal_masks.to(self.device)
            
            loss, p_loss, v_loss, acc = self.train_step(
                positions, moves, values, legal_masks
            )
            
            total_loss += loss
            total_policy_loss += p_loss
            total_value_loss += v_loss
            total_accuracy += acc
            n_batches += 1
            
            pbar.set_postfix({
                'loss': f'{loss:.4f}',
                'policy': f'{p_loss:.4f}',
                'value': f'{v_loss:.4f}',
                'acc': f'{acc:.4f}'
            })
        
        metrics = {
            'train_loss': total_loss / n_batches,
            'train_policy_loss': total_policy_loss / n_batches,
            'train_value_loss': total_value_loss / n_batches,
            'train_accuracy': total_accuracy / n_batches,
        }
        
        # Validation
        if val_loader is not None:
            val_loss, val_p_loss, val_v_loss, val_acc = self.validate(val_loader)
            metrics.update({
                'val_loss': val_loss,
                'val_policy_loss': val_p_loss,
                'val_value_loss': val_v_loss,
                'val_accuracy': val_acc
            })
            
            # Update learning rate based on validation loss
            self.scheduler.step(val_loss)
        
        # Record current learning rate
        metrics['learning_rate'] = self.optimizer.param_groups[0]['lr']
        
        return metrics
    
    def train(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        epochs: int = 10,
        save_dir: str = 'checkpoints',
        save_every: int = 1
    ) -> Dict[str, list]:
        """
        Full training loop.
        
        Args:
            train_loader: Training data loader
            val_loader: Optional validation data loader
            epochs: Number of epochs to train
            save_dir: Directory to save checkpoints
            save_every: Save checkpoint every N epochs
            
        Returns:
            Training history dictionary
        """
        os.makedirs(save_dir, exist_ok=True)
        
        best_val_loss = float('inf')
        
        for epoch in range(1, epochs + 1):
            print(f"\n{'='*50}")
            print(f"Epoch {epoch}/{epochs}")
            print(f"{'='*50}")
            
            metrics = self.train_epoch(train_loader, val_loader)
            
            # Log metrics
            print(f"\nTrain Loss: {metrics['train_loss']:.4f}")
            print(f"Train Policy Loss: {metrics['train_policy_loss']:.4f}")
            print(f"Train Value Loss: {metrics['train_value_loss']:.4f}")
            print(f"Train Accuracy: {metrics['train_accuracy']:.4f}")
            
            if val_loader is not None:
                print(f"Val Loss: {metrics['val_loss']:.4f}")
                print(f"Val Accuracy: {metrics['val_accuracy']:.4f}")
            
            print(f"Learning Rate: {metrics['learning_rate']:.6f}")
            
            # Update history
            self.history['train_loss'].append(metrics['train_loss'])
            self.history['policy_loss'].append(metrics['train_policy_loss'])
            self.history['value_loss'].append(metrics['train_value_loss'])
            self.history['policy_accuracy'].append(metrics['train_accuracy'])
            self.history['learning_rate'].append(metrics['learning_rate'])
            
            if val_loader is not None:
                self.history['val_loss'].append(metrics['val_loss'])
            
            # Save checkpoint
            if epoch % save_every == 0:
                checkpoint_path = os.path.join(save_dir, f'checkpoint_epoch_{epoch}.pt')
                save_model(self.model, checkpoint_path)
            
            # Save best model
            val_loss = metrics.get('val_loss', metrics['train_loss'])
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_path = os.path.join(save_dir, 'best_model.pt')
                save_model(self.model, best_path)
                print(f"New best model saved!")
        
        # Save final model
        final_path = os.path.join(save_dir, 'final_model.pt')
        save_model(self.model, final_path)
        
        # Save training history
        history_path = os.path.join(save_dir, 'training_history.json')
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)
        
        return self.history


def create_data_loaders(
    dataset: ChessDataset,
    batch_size: int = 256,
    train_split: float = 0.9,
    num_workers: int = 0
) -> Tuple[DataLoader, DataLoader]:
    """
    Create PyTorch DataLoaders from a ChessDataset.
    
    Args:
        dataset: ChessDataset object
        batch_size: Batch size
        train_split: Fraction of data for training
        num_workers: Number of data loading workers
        
    Returns:
        train_loader, val_loader
    """
    n_samples = len(dataset)
    indices = np.arange(n_samples)
    np.random.shuffle(indices)
    
    split_idx = int(n_samples * train_split)
    train_indices = indices[:split_idx]
    val_indices = indices[split_idx:]
    
    # Create tensors for training set
    train_positions = torch.stack([
        torch.from_numpy(dataset.positions[i]) for i in train_indices
    ])
    train_moves = torch.tensor([dataset.moves[i] for i in train_indices], dtype=torch.long)
    train_values = torch.tensor([dataset.values[i] for i in train_indices], dtype=torch.float32)
    train_masks = torch.stack([
        torch.from_numpy(dataset.legal_masks[i]) for i in train_indices
    ])
    
    train_dataset = TensorDataset(train_positions, train_moves, train_values, train_masks)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    # Create tensors for validation set
    val_positions = torch.stack([
        torch.from_numpy(dataset.positions[i]) for i in val_indices
    ])
    val_moves = torch.tensor([dataset.moves[i] for i in val_indices], dtype=torch.long)
    val_values = torch.tensor([dataset.values[i] for i in val_indices], dtype=torch.float32)
    val_masks = torch.stack([
        torch.from_numpy(dataset.legal_masks[i]) for i in val_indices
    ])
    
    val_dataset = TensorDataset(val_positions, val_moves, val_values, val_masks)
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader


def train_from_pgn(
    pgn_path: str,
    model_size: str = 'medium',
    epochs: int = 10,
    batch_size: int = 256,
    learning_rate: float = 0.001,
    max_games: Optional[int] = None,
    save_dir: str = 'checkpoints',
    device: Optional[str] = None
) -> ChessNet:
    """
    Train a chess model from a PGN file.
    
    Args:
        pgn_path: Path to PGN file
        model_size: Model size ('small', 'medium', 'large')
        epochs: Number of training epochs
        batch_size: Batch size
        learning_rate: Learning rate
        max_games: Maximum number of games to parse
        save_dir: Directory to save checkpoints
        device: Device to train on (None for auto-detect)
        
    Returns:
        Trained ChessNet model
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print(f"Training on device: {device}")
    
    # Parse PGN file
    dataset = parse_pgn_file(pgn_path, max_games=max_games)
    
    if len(dataset) == 0:
        raise ValueError("No training samples found in PGN file")
    
    # Create data loaders
    train_loader, val_loader = create_data_loaders(dataset, batch_size=batch_size)
    
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    
    # Create model
    from chess_model import create_model
    model = create_model(model_size, device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Create trainer
    trainer = ChessTrainer(model, device=device, learning_rate=learning_rate)
    
    # Train
    history = trainer.train(
        train_loader,
        val_loader,
        epochs=epochs,
        save_dir=save_dir
    )
    
    return model


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train Chess AI from PGN")
    parser.add_argument("pgn_file", type=str, help="Path to PGN file")
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=256, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--model-size", type=str, default="medium", 
                       choices=["small", "medium", "large"], help="Model size")
    parser.add_argument("--max-games", type=int, default=None, help="Max games to parse")
    parser.add_argument("--save-dir", type=str, default="checkpoints", help="Save directory")
    
    args = parser.parse_args()
    
    model = train_from_pgn(
        args.pgn_file,
        model_size=args.model_size,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        max_games=args.max_games,
        save_dir=args.save_dir
    )
