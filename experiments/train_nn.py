"""
Training script for neural network controller.
Generates expert demonstrations and trains NN via imitation learning.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import torch
from src.models.neural_network import FeedforwardController, DeepResidualController
from src.training.dataset import generate_expert_demonstrations, generate_dataset_with_noise
from src.training.trainer import ImitationLearner


def main():
    print("=" * 60)
    print("Neural Network Controller Training")
    print("=" * 60)
    
    # Configuration
    config = {
        'num_episodes': 200,
        'max_steps_per_episode': 200,
        'augmentation_factor': 2,
        'noise_level': 0.05,
        'batch_size': 128,
        'learning_rate': 1e-3,
        'num_epochs': 150,
        'model_type': 'deep_residual',  # 'feedforward' or 'deep_residual'
        'save_dir': 'models/nn_controller'
    }
    
    print("\nConfiguration:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    
    # Step 1: Generate expert demonstrations
    print("\n" + "=" * 60)
    print("Step 1: Generating Expert Demonstrations")
    print("=" * 60)
    
    states, targets, torques = generate_expert_demonstrations(
        num_episodes=config['num_episodes'],
        max_steps=config['max_steps_per_episode'],
        use_random_targets=True,
        verbose=True
    )
    
    print(f"\nGenerated {len(states)} samples from expert (PID controller)")
    
    # Step 2: Data augmentation
    print("\n" + "=" * 60)
    print("Step 2: Data Augmentation")
    print("=" * 60)
    
    states_aug, targets_aug, torques_aug = generate_dataset_with_noise(
        states, targets, torques,
        noise_level=config['noise_level'],
        augmentation_factor=config['augmentation_factor']
    )
    
    print(f"Augmented dataset size: {len(states_aug)} samples")
    print(f"Augmentation factor: {config['augmentation_factor']}x")
    
    # Step 3: Create model
    print("\n" + "=" * 60)
    print("Step 3: Creating Neural Network Model")
    print("=" * 60)
    
    if config['model_type'] == 'feedforward':
        model = FeedforwardController(
            input_dim=6,
            hidden_dims=(128, 64, 32),
            output_dim=2,
            activation='relu'
        )
    elif config['model_type'] == 'deep_residual':
        model = DeepResidualController(
            input_dim=6,
            hidden_dim=128,
            num_residual_blocks=4,
            output_dim=2,
            activation='relu'
        )
    else:
        raise ValueError(f"Unknown model type: {config['model_type']}")
    
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model type: {config['model_type']}")
    print(f"Total parameters: {num_params:,}")
    
    # Step 4: Train model
    print("\n" + "=" * 60)
    print("Step 4: Training Neural Network")
    print("=" * 60)
    
    # Check if CUDA is available
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    learner = ImitationLearner(
        model=model,
        learning_rate=config['learning_rate'],
        batch_size=config['batch_size'],
        device=device
    )
    
    history = learner.learn_from_demonstrations(
        states_aug,
        targets_aug,
        torques_aug,
        num_epochs=config['num_epochs'],
        train_split=0.8,
        save_dir=config['save_dir']
    )
    
    # Step 5: Save final model
    print("\n" + "=" * 60)
    print("Step 5: Saving Model")
    print("=" * 60)
    
    os.makedirs(config['save_dir'], exist_ok=True)
    final_model_path = os.path.join(config['save_dir'], 'final_model.pt')
    torch.save(model.state_dict(), final_model_path)
    print(f"Final model saved to: {final_model_path}")
    
    # Save configuration
    config_path = os.path.join(config['save_dir'], 'config.txt')
    with open(config_path, 'w') as f:
        for key, value in config.items():
            f.write(f"{key}: {value}\n")
    print(f"Configuration saved to: {config_path}")
    
    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print(f"\nBest model: {config['save_dir']}/best_model.pt")
    print(f"Final model: {final_model_path}")
    print(f"Training history plot: {config['save_dir']}/training_history.png")
    
    # Print final metrics
    print(f"\nFinal Training Loss: {history['train_loss'][-1]:.6f}")
    print(f"Final Validation Loss: {history['val_loss'][-1]:.6f}")
    print(f"Best Validation Loss: {min(history['val_loss']):.6f}")


if __name__ == '__main__':
    main()

