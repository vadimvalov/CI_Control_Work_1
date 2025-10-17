"""
Dataset generation for training neural network controllers.
Generates expert demonstrations using PID controller.
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Tuple, Optional
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from src.simulation.environment import ArmControlEnvironment
from src.simulation.robotic_arm import RoboticArm2DOF
from src.controllers.pid_controller import JointSpacePIDController


class ControlDataset(Dataset):
    """
    Dataset for supervised learning of control policy.
    Each sample is (state, target) -> torques
    """
    
    def __init__(
        self,
        states: np.ndarray,
        targets: np.ndarray,
        torques: np.ndarray
    ):
        """
        Initialize dataset.
        
        Args:
            states: State vectors [θ1, θ2, θ̇1, θ̇2]
            targets: Target positions [x, y]
            torques: Control torques [τ1, τ2]
        """
        self.states = torch.FloatTensor(states)
        self.targets = torch.FloatTensor(targets)
        self.torques = torch.FloatTensor(torques)
        
    def __len__(self) -> int:
        return len(self.states)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        # Input: concatenate state and target
        input_data = torch.cat([self.states[idx], self.targets[idx]])
        
        # Output: torques normalized by max_torque
        output_data = self.torques[idx] / 10.0  # Normalize to [-1, 1]
        
        return input_data, output_data
    
    def get_statistics(self) -> dict:
        """Get dataset statistics."""
        return {
            'num_samples': len(self),
            'state_mean': self.states.mean(dim=0).numpy(),
            'state_std': self.states.std(dim=0).numpy(),
            'target_mean': self.targets.mean(dim=0).numpy(),
            'target_std': self.targets.std(dim=0).numpy(),
            'torque_mean': self.torques.mean(dim=0).numpy(),
            'torque_std': self.torques.std(dim=0).numpy()
        }


def generate_expert_demonstrations(
    num_episodes: int = 100,
    max_steps: int = 200,
    use_random_targets: bool = True,
    verbose: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate expert demonstrations using PID controller.
    
    Args:
        num_episodes: Number of episodes to generate
        max_steps: Maximum steps per episode
        use_random_targets: Use random targets or fixed targets
        verbose: Print progress
        
    Returns:
        (states, targets, torques) arrays
    """
    env = ArmControlEnvironment(max_steps=max_steps)
    arm = env.arm
    pid_controller = JointSpacePIDController()
    
    all_states = []
    all_targets = []
    all_torques = []
    
    successful_episodes = 0
    
    for episode in range(num_episodes):
        # Reset environment
        if use_random_targets:
            obs = env.reset()
        else:
            # Fixed target
            target = np.array([1.5, 0.5])
            obs = env.reset(target=target)
        
        pid_controller.reset()
        
        episode_success = False
        
        for step in range(max_steps):
            # Get current state
            current_state = obs['state']
            target_pos = obs['target_pos']
            
            # Compute target joint angles using inverse kinematics
            ik_result = arm.inverse_kinematics(target_pos[0], target_pos[1])
            
            if ik_result is None:
                # Target unreachable, skip
                break
            
            target_angles = np.array(ik_result)
            current_angles = current_state[:2]
            
            # Compute control using PID
            torques = pid_controller.compute(target_angles, current_angles, env.dt)
            
            # Store data
            all_states.append(current_state.copy())
            all_targets.append(target_pos.copy())
            all_torques.append(torques.copy())
            
            # Step environment
            obs, reward, done, info = env.step(torques)
            
            if info['success']:
                episode_success = True
            
            if done:
                break
        
        if episode_success:
            successful_episodes += 1
        
        if verbose and (episode + 1) % 10 == 0:
            print(f"Episode {episode + 1}/{num_episodes}, "
                  f"Success rate: {successful_episodes/(episode+1)*100:.1f}%")
    
    states = np.array(all_states)
    targets = np.array(all_targets)
    torques = np.array(all_torques)
    
    if verbose:
        print(f"\nDataset generation complete!")
        print(f"Total samples: {len(states)}")
        print(f"Successful episodes: {successful_episodes}/{num_episodes}")
    
    return states, targets, torques


def generate_dataset_with_noise(
    base_states: np.ndarray,
    base_targets: np.ndarray,
    base_torques: np.ndarray,
    noise_level: float = 0.1,
    augmentation_factor: int = 2
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Augment dataset with noisy variations.
    
    Args:
        base_states: Base state data
        base_targets: Base target data
        base_torques: Base torque data
        noise_level: Standard deviation of noise
        augmentation_factor: Number of noisy copies per sample
        
    Returns:
        Augmented (states, targets, torques)
    """
    augmented_states = [base_states]
    augmented_targets = [base_targets]
    augmented_torques = [base_torques]
    
    for _ in range(augmentation_factor - 1):
        # Add noise to states
        state_noise = np.random.normal(0, noise_level, base_states.shape)
        noisy_states = base_states + state_noise
        
        # Add small noise to torques (output should be similar)
        torque_noise = np.random.normal(0, noise_level * 0.5, base_torques.shape)
        noisy_torques = base_torques + torque_noise
        
        augmented_states.append(noisy_states)
        augmented_targets.append(base_targets.copy())
        augmented_torques.append(noisy_torques)
    
    states = np.vstack(augmented_states)
    targets = np.vstack(augmented_targets)
    torques = np.vstack(augmented_torques)
    
    return states, targets, torques


def create_dataloaders(
    states: np.ndarray,
    targets: np.ndarray,
    torques: np.ndarray,
    batch_size: int = 64,
    train_split: float = 0.8,
    shuffle: bool = True
) -> Tuple[DataLoader, DataLoader]:
    """
    Create train and validation dataloaders.
    
    Args:
        states: State data
        targets: Target data
        torques: Torque data
        batch_size: Batch size
        train_split: Fraction of data for training
        shuffle: Shuffle data
        
    Returns:
        (train_loader, val_loader)
    """
    # Shuffle data
    if shuffle:
        indices = np.random.permutation(len(states))
        states = states[indices]
        targets = targets[indices]
        torques = torques[indices]
    
    # Split data
    split_idx = int(len(states) * train_split)
    
    train_states = states[:split_idx]
    train_targets = targets[:split_idx]
    train_torques = torques[:split_idx]
    
    val_states = states[split_idx:]
    val_targets = targets[split_idx:]
    val_torques = torques[split_idx:]
    
    # Create datasets
    train_dataset = ControlDataset(train_states, train_targets, train_torques)
    val_dataset = ControlDataset(val_states, val_targets, val_torques)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )
    
    return train_loader, val_loader


if __name__ == '__main__':
    # Test dataset generation
    print("Generating expert demonstrations...")
    states, targets, torques = generate_expert_demonstrations(
        num_episodes=10,
        max_steps=100,
        verbose=True
    )
    
    print(f"\nDataset shapes:")
    print(f"States: {states.shape}")
    print(f"Targets: {targets.shape}")
    print(f"Torques: {torques.shape}")
    
    # Create dataloaders
    train_loader, val_loader = create_dataloaders(
        states, targets, torques, batch_size=32
    )
    
    print(f"\nDataloader info:")
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")

