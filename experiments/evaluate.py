"""
Evaluation script for controllers.
Evaluates both PID and neural network controllers on test scenarios.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List
from src.simulation.environment import ArmControlEnvironment
from src.simulation.robotic_arm import RoboticArm2DOF
from src.controllers.pid_controller import JointSpacePIDController
from src.controllers.nn_controller import NeuralNetworkController
from src.models.neural_network import DeepResidualController


def evaluate_controller(
    controller,
    controller_type: str,
    num_episodes: int = 50,
    max_steps: int = 200,
    verbose: bool = True
) -> Dict:
    """
    Evaluate a controller on multiple episodes.
    
    Args:
        controller: Controller instance
        controller_type: 'pid' or 'nn'
        num_episodes: Number of test episodes
        max_steps: Maximum steps per episode
        verbose: Print progress
        
    Returns:
        Dictionary with evaluation metrics
    """
    env = ArmControlEnvironment(max_steps=max_steps)
    arm = env.arm
    
    results = {
        'success': [],
        'final_distance': [],
        'avg_distance': [],
        'control_effort': [],
        'settling_time': [],
        'trajectories': []
    }
    
    for episode in range(num_episodes):
        # Reset environment with random target
        obs = env.reset()
        controller.reset()
        
        episode_distances = []
        episode_torques = []
        trajectory = []
        success = False
        settling_time = max_steps
        
        for step in range(max_steps):
            current_state = obs['state']
            target_pos = obs['target_pos']
            distance = obs['distance_to_target']
            
            # Record trajectory
            ee_pos = obs['end_effector_pos']
            trajectory.append({
                'state': current_state.copy(),
                'ee_pos': ee_pos.copy(),
                'target': target_pos.copy(),
                'distance': distance
            })
            
            episode_distances.append(distance)
            
            # Compute control
            if controller_type == 'pid':
                # Use inverse kinematics for target angles
                ik_result = arm.inverse_kinematics(target_pos[0], target_pos[1])
                if ik_result is None:
                    torques = np.zeros(2)
                else:
                    target_angles = np.array(ik_result)
                    current_angles = current_state[:2]
                    torques = controller.compute(target_angles, current_angles, env.dt)
            else:  # nn
                torques = controller.compute(target_pos, current_state, env.dt)
            
            episode_torques.append(torques.copy())
            
            # Step environment
            obs, reward, done, info = env.step(torques)
            
            # Check for success and settling
            if distance < 0.05 and not success:
                success = True
                settling_time = step
            
            if done:
                break
        
        # Store results
        results['success'].append(success)
        results['final_distance'].append(episode_distances[-1])
        results['avg_distance'].append(np.mean(episode_distances))
        results['control_effort'].append(np.sum(np.array(episode_torques)**2))
        results['settling_time'].append(settling_time if success else max_steps)
        
        # Store some trajectories for visualization
        if episode < 5:
            results['trajectories'].append(trajectory)
        
        if verbose and (episode + 1) % 10 == 0:
            success_rate = np.mean(results['success'][:episode+1]) * 100
            avg_dist = np.mean(results['avg_distance'][:episode+1])
            print(f"Episode {episode+1}/{num_episodes}: "
                  f"Success rate: {success_rate:.1f}%, "
                  f"Avg distance: {avg_dist:.4f}")
    
    # Compute summary statistics
    summary = {
        'success_rate': np.mean(results['success']) * 100,
        'avg_final_distance': np.mean(results['final_distance']),
        'avg_distance': np.mean(results['avg_distance']),
        'avg_control_effort': np.mean(results['control_effort']),
        'avg_settling_time': np.mean([t for t, s in zip(results['settling_time'], results['success']) if s]),
        'std_final_distance': np.std(results['final_distance']),
        'std_control_effort': np.std(results['control_effort'])
    }
    
    results['summary'] = summary
    
    return results


def visualize_trajectory(trajectory: List[Dict], title: str, save_path: str = None):
    """Visualize a single trajectory."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Extract data
    steps = list(range(len(trajectory)))
    distances = [t['distance'] for t in trajectory]
    ee_x = [t['ee_pos'][0] for t in trajectory]
    ee_y = [t['ee_pos'][1] for t in trajectory]
    target_x = trajectory[0]['target'][0]
    target_y = trajectory[0]['target'][1]
    theta1 = [t['state'][0] for t in trajectory]
    theta2 = [t['state'][1] for t in trajectory]
    
    # Plot 1: Distance to target over time
    axes[0, 0].plot(steps, distances, 'b-', linewidth=2)
    axes[0, 0].axhline(y=0.05, color='r', linestyle='--', label='Success threshold')
    axes[0, 0].set_xlabel('Step')
    axes[0, 0].set_ylabel('Distance to Target (m)')
    axes[0, 0].set_title('Distance to Target')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()
    
    # Plot 2: End effector trajectory
    axes[0, 1].plot(ee_x, ee_y, 'b-', linewidth=2, label='End Effector Path')
    axes[0, 1].plot(ee_x[0], ee_y[0], 'go', markersize=10, label='Start')
    axes[0, 1].plot(ee_x[-1], ee_y[-1], 'bo', markersize=10, label='End')
    axes[0, 1].plot(target_x, target_y, 'r*', markersize=20, label='Target')
    
    # Draw workspace
    circle = plt.Circle((0, 0), 2.0, fill=False, linestyle='--', color='gray')
    axes[0, 1].add_patch(circle)
    
    axes[0, 1].set_xlabel('X (m)')
    axes[0, 1].set_ylabel('Y (m)')
    axes[0, 1].set_title('End Effector Trajectory')
    axes[0, 1].set_aspect('equal')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()
    axes[0, 1].set_xlim(-2.5, 2.5)
    axes[0, 1].set_ylim(-2.5, 2.5)
    
    # Plot 3: Joint angles over time
    axes[1, 0].plot(steps, np.rad2deg(theta1), label='θ₁', linewidth=2)
    axes[1, 0].plot(steps, np.rad2deg(theta2), label='θ₂', linewidth=2)
    axes[1, 0].set_xlabel('Step')
    axes[1, 0].set_ylabel('Angle (degrees)')
    axes[1, 0].set_title('Joint Angles')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend()
    
    # Plot 4: Phase portrait (position vs velocity for joint 1)
    theta1_dot = [t['state'][2] for t in trajectory]
    axes[1, 1].plot(np.rad2deg(theta1), theta1_dot, 'b-', linewidth=2)
    axes[1, 1].plot(np.rad2deg(theta1[0]), theta1_dot[0], 'go', markersize=10, label='Start')
    axes[1, 1].plot(np.rad2deg(theta1[-1]), theta1_dot[-1], 'ro', markersize=10, label='End')
    axes[1, 1].set_xlabel('θ₁ (degrees)')
    axes[1, 1].set_ylabel('θ̇₁ (rad/s)')
    axes[1, 1].set_title('Phase Portrait (Joint 1)')
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend()
    
    fig.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Trajectory plot saved to {save_path}")
    
    plt.show()


def main():
    print("=" * 60)
    print("Controller Evaluation")
    print("=" * 60)
    
    # Configuration
    num_episodes = 50
    max_steps = 200
    model_path = 'models/nn_controller/best_model.pt'
    results_dir = 'results'
    
    os.makedirs(results_dir, exist_ok=True)
    
    # Evaluate PID Controller
    print("\n" + "=" * 60)
    print("Evaluating PID Controller")
    print("=" * 60)
    
    pid_controller = JointSpacePIDController()
    pid_results = evaluate_controller(
        pid_controller,
        'pid',
        num_episodes=num_episodes,
        max_steps=max_steps,
        verbose=True
    )
    
    print("\nPID Controller Results:")
    for key, value in pid_results['summary'].items():
        print(f"  {key}: {value:.4f}")
    
    # Evaluate Neural Network Controller
    print("\n" + "=" * 60)
    print("Evaluating Neural Network Controller")
    print("=" * 60)
    
    # Load trained model
    if os.path.exists(model_path):
        nn_controller = NeuralNetworkController(
            model_type='deep_residual',
            model_path=model_path,
            max_torque=10.0
        )
        
        nn_results = evaluate_controller(
            nn_controller,
            'nn',
            num_episodes=num_episodes,
            max_steps=max_steps,
            verbose=True
        )
        
        print("\nNeural Network Controller Results:")
        for key, value in nn_results['summary'].items():
            print(f"  {key}: {value:.4f}")
        
        # Visualize sample trajectories
        print("\n" + "=" * 60)
        print("Visualizing Sample Trajectories")
        print("=" * 60)
        
        if pid_results['trajectories']:
            visualize_trajectory(
                pid_results['trajectories'][0],
                'PID Controller - Sample Trajectory',
                os.path.join(results_dir, 'pid_trajectory.png')
            )
        
        if nn_results['trajectories']:
            visualize_trajectory(
                nn_results['trajectories'][0],
                'Neural Network Controller - Sample Trajectory',
                os.path.join(results_dir, 'nn_trajectory.png')
            )
        
        # Save results
        import pickle
        with open(os.path.join(results_dir, 'evaluation_results.pkl'), 'wb') as f:
            pickle.dump({
                'pid': pid_results,
                'nn': nn_results
            }, f)
        print(f"\nResults saved to {results_dir}/evaluation_results.pkl")
        
    else:
        print(f"\nWarning: Neural network model not found at {model_path}")
        print("Please run train_nn.py first to train the model.")
    
    print("\n" + "=" * 60)
    print("Evaluation Complete!")
    print("=" * 60)


if __name__ == '__main__':
    main()

