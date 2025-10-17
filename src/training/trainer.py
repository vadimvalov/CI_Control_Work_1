"""
Training loop for neural network controllers.
Implements supervised learning from expert demonstrations.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from typing import Optional, Dict, List
from tqdm import tqdm
import matplotlib.pyplot as plt
import os


class ControllerTrainer:
    """
    Trainer for neural network controllers.
    Implements supervised learning with various loss functions and regularization.
    """
    
    def __init__(
        self,
        model: nn.Module,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-5,
        device: str = 'cpu'
    ):
        """
        Initialize trainer.
        
        Args:
            model: Neural network model
            learning_rate: Learning rate
            weight_decay: L2 regularization coefficient
            device: Device to train on ('cpu' or 'cuda')
        """
        self.model = model
        self.device = device
        self.model.to(device)
        
        # Optimizer
        self.optimizer = optim.Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        # Loss function
        self.criterion = nn.MSELoss()
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=10
        )
        
        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'learning_rate': []
        }
        
    def train_epoch(self, train_loader: DataLoader) -> float:
        """
        Train for one epoch.
        
        Args:
            train_loader: Training data loader
            
        Returns:
            Average training loss
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for inputs, targets in train_loader:
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            outputs = self.model(inputs)
            
            # Compute loss
            loss = self.criterion(outputs, targets)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            # Update weights
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        avg_loss = total_loss / num_batches
        return avg_loss
    
    def validate(self, val_loader: DataLoader) -> float:
        """
        Validate model.
        
        Args:
            val_loader: Validation data loader
            
        Returns:
            Average validation loss
        """
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)
                
                # Forward pass
                outputs = self.model(inputs)
                
                # Compute loss
                loss = self.criterion(outputs, targets)
                
                total_loss += loss.item()
                num_batches += 1
        
        avg_loss = total_loss / num_batches
        return avg_loss
    
    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        num_epochs: int = 100,
        early_stopping_patience: int = 20,
        save_path: Optional[str] = None,
        verbose: bool = True
    ) -> Dict[str, List[float]]:
        """
        Full training loop with early stopping.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            num_epochs: Maximum number of epochs
            early_stopping_patience: Patience for early stopping
            save_path: Path to save best model
            verbose: Print progress
            
        Returns:
            Training history
        """
        best_val_loss = float('inf')
        patience_counter = 0
        
        if verbose:
            print(f"Training on device: {self.device}")
            print(f"Model parameters: {sum(p.numel() for p in self.model.parameters())}")
        
        for epoch in range(num_epochs):
            # Train
            train_loss = self.train_epoch(train_loader)
            
            # Validate
            val_loss = self.validate(val_loader)
            
            # Update learning rate
            self.scheduler.step(val_loss)
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Store history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['learning_rate'].append(current_lr)
            
            # Print progress
            if verbose and (epoch + 1) % 5 == 0:
                print(f"Epoch [{epoch+1}/{num_epochs}] "
                      f"Train Loss: {train_loss:.6f} "
                      f"Val Loss: {val_loss:.6f} "
                      f"LR: {current_lr:.6f}")
            
            # Early stopping check
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                
                # Save best model
                if save_path is not None:
                    torch.save(self.model.state_dict(), save_path)
                    if verbose:
                        print(f"  -> Best model saved (val_loss: {val_loss:.6f})")
            else:
                patience_counter += 1
            
            # Early stopping
            if patience_counter >= early_stopping_patience:
                if verbose:
                    print(f"\nEarly stopping triggered after epoch {epoch+1}")
                break
        
        if verbose:
            print(f"\nTraining complete!")
            print(f"Best validation loss: {best_val_loss:.6f}")
        
        return self.history
    
    def plot_training_history(self, save_path: Optional[str] = None):
        """Plot training history."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Loss plot
        ax1.plot(self.history['train_loss'], label='Train Loss')
        ax1.plot(self.history['val_loss'], label='Val Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Learning rate plot
        ax2.plot(self.history['learning_rate'])
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Learning Rate')
        ax2.set_title('Learning Rate Schedule')
        ax2.set_yscale('log')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Training history plot saved to {save_path}")
        
        plt.show()


class ImitationLearner:
    """
    High-level interface for imitation learning.
    Combines data generation, training, and evaluation.
    """
    
    def __init__(
        self,
        model: nn.Module,
        learning_rate: float = 1e-3,
        batch_size: int = 64,
        device: str = 'cpu'
    ):
        """
        Initialize imitation learner.
        
        Args:
            model: Neural network model
            learning_rate: Learning rate
            batch_size: Batch size
            device: Training device
        """
        self.model = model
        self.batch_size = batch_size
        self.trainer = ControllerTrainer(model, learning_rate, device=device)
        
    def learn_from_demonstrations(
        self,
        states: np.ndarray,
        targets: np.ndarray,
        torques: np.ndarray,
        num_epochs: int = 100,
        train_split: float = 0.8,
        save_dir: str = 'models'
    ):
        """
        Learn control policy from expert demonstrations.
        
        Args:
            states: Expert state trajectories
            targets: Target positions
            torques: Expert torque commands
            num_epochs: Number of training epochs
            train_split: Train/validation split ratio
            save_dir: Directory to save model
        """
        from .dataset import create_dataloaders
        
        # Create dataloaders
        print("Creating dataloaders...")
        train_loader, val_loader = create_dataloaders(
            states, targets, torques,
            batch_size=self.batch_size,
            train_split=train_split
        )
        
        print(f"Training samples: {len(train_loader.dataset)}")
        print(f"Validation samples: {len(val_loader.dataset)}")
        
        # Create save directory
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, 'best_model.pt')
        
        # Train
        print("\nStarting training...")
        history = self.trainer.train(
            train_loader,
            val_loader,
            num_epochs=num_epochs,
            save_path=save_path,
            verbose=True
        )
        
        # Plot training history
        plot_path = os.path.join(save_dir, 'training_history.png')
        self.trainer.plot_training_history(save_path=plot_path)
        
        return history

