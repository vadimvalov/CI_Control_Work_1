"""
Neural network architectures for robotic arm control.
Implements feedforward and recurrent networks.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional


class FeedforwardController(nn.Module):
    """
    Simple feedforward neural network controller.
    Maps state and target to control torques.
    
    Input: [θ1, θ2, θ̇1, θ̇2, x_target, y_target]
    Output: [τ1, τ2]
    """
    
    def __init__(
        self,
        input_dim: int = 6,
        hidden_dims: Tuple[int, ...] = (128, 64, 32),
        output_dim: int = 2,
        activation: str = 'relu',
        output_activation: str = 'tanh'
    ):
        """
        Initialize feedforward controller.
        
        Args:
            input_dim: Input dimension
            hidden_dims: Tuple of hidden layer dimensions
            output_dim: Output dimension (number of joints)
            activation: Activation function ('relu', 'tanh', 'elu')
            output_activation: Output activation ('tanh', 'linear')
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        
        # Build network layers
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(self._get_activation(activation))
            prev_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(prev_dim, output_dim))
        
        if output_activation == 'tanh':
            layers.append(nn.Tanh())
        
        self.network = nn.Sequential(*layers)
        
        # Initialize weights
        self._initialize_weights()
        
    def _get_activation(self, activation: str) -> nn.Module:
        """Get activation function."""
        if activation == 'relu':
            return nn.ReLU()
        elif activation == 'tanh':
            return nn.Tanh()
        elif activation == 'elu':
            return nn.ELU()
        else:
            raise ValueError(f"Unknown activation: {activation}")
    
    def _initialize_weights(self):
        """Initialize network weights using Xavier initialization."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, input_dim)
            
        Returns:
            Output tensor of shape (batch_size, output_dim)
        """
        return self.network(x)
    
    def predict(self, state: np.ndarray, target: np.ndarray, max_torque: float = 10.0) -> np.ndarray:
        """
        Predict control torques for given state and target.
        
        Args:
            state: Current state [θ1, θ2, θ̇1, θ̇2]
            target: Target position [x, y]
            max_torque: Maximum torque magnitude
            
        Returns:
            Control torques [τ1, τ2]
        """
        # Prepare input
        input_data = np.concatenate([state, target])
        input_tensor = torch.FloatTensor(input_data).unsqueeze(0)
        
        # Predict
        with torch.no_grad():
            output = self.forward(input_tensor)
        
        torques = output.squeeze().numpy() * max_torque
        
        return torques


class ResidualBlock(nn.Module):
    """Residual block for deeper networks."""
    
    def __init__(self, dim: int, activation: str = 'relu'):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.activation = self._get_activation(activation)
        
    def _get_activation(self, activation: str) -> nn.Module:
        if activation == 'relu':
            return nn.ReLU()
        elif activation == 'tanh':
            return nn.Tanh()
        elif activation == 'elu':
            return nn.ELU()
        else:
            raise ValueError(f"Unknown activation: {activation}")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.activation(self.fc1(x))
        out = self.fc2(out)
        out = out + residual
        out = self.activation(out)
        return out


class DeepResidualController(nn.Module):
    """
    Deep residual network controller with skip connections.
    More powerful architecture for complex control tasks.
    """
    
    def __init__(
        self,
        input_dim: int = 6,
        hidden_dim: int = 128,
        num_residual_blocks: int = 4,
        output_dim: int = 2,
        activation: str = 'relu'
    ):
        """
        Initialize deep residual controller.
        
        Args:
            input_dim: Input dimension
            hidden_dim: Hidden layer dimension
            num_residual_blocks: Number of residual blocks
            output_dim: Output dimension
            activation: Activation function
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        
        # Input projection
        self.input_layer = nn.Linear(input_dim, hidden_dim)
        self.activation = self._get_activation(activation)
        
        # Residual blocks
        self.residual_blocks = nn.ModuleList([
            ResidualBlock(hidden_dim, activation) for _ in range(num_residual_blocks)
        ])
        
        # Output projection
        self.output_layer = nn.Linear(hidden_dim, output_dim)
        self.output_activation = nn.Tanh()
        
        self._initialize_weights()
        
    def _get_activation(self, activation: str) -> nn.Module:
        if activation == 'relu':
            return nn.ReLU()
        elif activation == 'tanh':
            return nn.Tanh()
        elif activation == 'elu':
            return nn.ELU()
        else:
            raise ValueError(f"Unknown activation: {activation}")
    
    def _initialize_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input projection
        x = self.activation(self.input_layer(x))
        
        # Residual blocks
        for block in self.residual_blocks:
            x = block(x)
        
        # Output projection
        x = self.output_layer(x)
        x = self.output_activation(x)
        
        return x
    
    def predict(self, state: np.ndarray, target: np.ndarray, max_torque: float = 10.0) -> np.ndarray:
        """Predict control torques."""
        input_data = np.concatenate([state, target])
        input_tensor = torch.FloatTensor(input_data).unsqueeze(0)
        
        with torch.no_grad():
            output = self.forward(input_tensor)
        
        torques = output.squeeze().numpy() * max_torque
        
        return torques


class LSTMController(nn.Module):
    """
    LSTM-based controller for temporal control.
    Can leverage sequence information for better control.
    """
    
    def __init__(
        self,
        input_dim: int = 6,
        hidden_dim: int = 64,
        num_layers: int = 2,
        output_dim: int = 2
    ):
        """
        Initialize LSTM controller.
        
        Args:
            input_dim: Input dimension
            hidden_dim: LSTM hidden dimension
            num_layers: Number of LSTM layers
            output_dim: Output dimension
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.output_dim = output_dim
        
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)
        self.output_activation = nn.Tanh()
        
        self._initialize_weights()
        
    def _initialize_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
    
    def forward(
        self,
        x: torch.Tensor,
        hidden: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_dim)
            hidden: Hidden state tuple (h, c)
            
        Returns:
            (output, hidden_state)
        """
        # LSTM forward
        lstm_out, hidden = self.lstm(x, hidden)
        
        # Take last output
        if len(lstm_out.shape) == 3:
            last_output = lstm_out[:, -1, :]
        else:
            last_output = lstm_out
        
        # FC layer
        output = self.fc(last_output)
        output = self.output_activation(output)
        
        return output, hidden
    
    def predict(
        self,
        state: np.ndarray,
        target: np.ndarray,
        hidden: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        max_torque: float = 10.0
    ) -> Tuple[np.ndarray, Tuple[torch.Tensor, torch.Tensor]]:
        """Predict control torques with hidden state."""
        input_data = np.concatenate([state, target])
        input_tensor = torch.FloatTensor(input_data).unsqueeze(0).unsqueeze(0)
        
        with torch.no_grad():
            output, hidden = self.forward(input_tensor, hidden)
        
        torques = output.squeeze().numpy() * max_torque
        
        return torques, hidden
    
    def reset_hidden(self, batch_size: int = 1) -> Tuple[torch.Tensor, torch.Tensor]:
        """Reset hidden state."""
        h = torch.zeros(self.num_layers, batch_size, self.hidden_dim)
        c = torch.zeros(self.num_layers, batch_size, self.hidden_dim)
        return (h, c)

