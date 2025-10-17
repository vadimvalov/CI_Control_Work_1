"""
Neural network controller wrapper.
Provides a unified interface for NN-based control.
"""

import numpy as np
import torch
from typing import Optional
from ..models.neural_network import FeedforwardController, DeepResidualController, LSTMController


class NeuralNetworkController:
    """
    Neural network controller wrapper.
    Provides consistent interface with PID controllers.
    """
    
    def __init__(
        self,
        model_type: str = 'feedforward',
        model_path: Optional[str] = None,
        max_torque: float = 10.0,
        **model_kwargs
    ):
        """
        Initialize neural network controller.
        
        Args:
            model_type: Type of model ('feedforward', 'deep_residual', 'lstm')
            model_path: Path to pretrained model weights
            max_torque: Maximum torque magnitude
            **model_kwargs: Additional arguments for model initialization
        """
        self.model_type = model_type
        self.max_torque = max_torque
        
        # Create model
        if model_type == 'feedforward':
            self.model = FeedforwardController(**model_kwargs)
        elif model_type == 'deep_residual':
            self.model = DeepResidualController(**model_kwargs)
        elif model_type == 'lstm':
            self.model = LSTMController(**model_kwargs)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        # Load pretrained weights if provided
        if model_path is not None:
            self.load(model_path)
        
        self.model.eval()
        
        # For LSTM models
        self.hidden = None
        
    def reset(self):
        """Reset controller state."""
        if self.model_type == 'lstm':
            self.hidden = self.model.reset_hidden(batch_size=1)
        
    def compute(
        self,
        target_pos: np.ndarray,
        current_state: np.ndarray,
        dt: float = 0.01
    ) -> np.ndarray:
        """
        Compute control torques.
        
        Args:
            target_pos: Target end-effector position [x, y]
            current_state: Current arm state [θ1, θ2, θ̇1, θ̇2]
            dt: Time step (not used, kept for interface consistency)
            
        Returns:
            Control torques [τ1, τ2]
        """
        if self.model_type == 'lstm':
            torques, self.hidden = self.model.predict(
                current_state,
                target_pos,
                self.hidden,
                self.max_torque
            )
        else:
            torques = self.model.predict(current_state, target_pos, self.max_torque)
        
        return torques
    
    def save(self, path: str):
        """Save model weights."""
        torch.save(self.model.state_dict(), path)
        print(f"Model saved to {path}")
    
    def load(self, path: str):
        """Load model weights."""
        self.model.load_state_dict(torch.load(path, map_location='cpu'))
        print(f"Model loaded from {path}")
    
    def train_mode(self):
        """Set model to training mode."""
        self.model.train()
    
    def eval_mode(self):
        """Set model to evaluation mode."""
        self.model.eval()

