"""
Visualization tools for robotic arm control analysis.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Circle
from typing import List, Dict, Optional
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from src.simulation.robotic_arm import RoboticArm2DOF
from src.simulation.environment import ArmControlEnvironment


def create_arm_animation(
    trajectory: List[Dict],
    target_pos: np.ndarray,
    title: str = "Robotic Arm Animation",
    save_path: Optional[str] = None,
    interval: int = 50
):
    """
    Create an animation of the robotic arm following a trajectory.
    
    Args:
        trajectory: List of trajectory points with state information
        target_pos: Target position [x, y]
        title: Animation title
        save_path: Path to save animation (if None, display only)
        interval: Animation interval in milliseconds
    """
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # Setup plot
    ax.set_xlim(-2.5, 2.5)
    ax.set_ylim(-2.5, 2.5)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.set_xlabel('X (m)', fontsize=12)
    ax.set_ylabel('Y (m)', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    # Draw workspace
    workspace = Circle((0, 0), 2.0, fill=False, linestyle='--', color='gray', linewidth=2)
    ax.add_patch(workspace)
    
    # Draw target
    ax.plot(target_pos[0], target_pos[1], 'r*', markersize=30, label='Target', zorder=10)
    
    # Initialize arm elements
    link1_line, = ax.plot([], [], 'b-', linewidth=4, label='Link 1')
    link2_line, = ax.plot([], [], 'r-', linewidth=4, label='Link 2')
    base_point, = ax.plot([], [], 'ko', markersize=12)
    elbow_point, = ax.plot([], [], 'go', markersize=10)
    ee_point, = ax.plot([], [], 'ro', markersize=10, label='End Effector')
    
    # Trajectory trail
    ee_trail_x, ee_trail_y = [], []
    trail_line, = ax.plot([], [], 'b--', linewidth=1, alpha=0.5, label='Path')
    
    # Distance text
    distance_text = ax.text(0.02, 0.98, '', transform=ax.transAxes,
                           verticalalignment='top', fontsize=10,
                           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    ax.legend(loc='upper right')
    
    # Create arm instance to compute positions
    arm = RoboticArm2DOF()
    
    def init():
        """Initialize animation."""
        link1_line.set_data([], [])
        link2_line.set_data([], [])
        base_point.set_data([], [])
        elbow_point.set_data([], [])
        ee_point.set_data([], [])
        trail_line.set_data([], [])
        distance_text.set_text('')
        return link1_line, link2_line, base_point, elbow_point, ee_point, trail_line, distance_text
    
    def animate(frame):
        """Animation function."""
        if frame >= len(trajectory):
            return link1_line, link2_line, base_point, elbow_point, ee_point, trail_line, distance_text
        
        # Get current state
        state = trajectory[frame]['state']
        theta1, theta2 = state[0], state[1]
        
        # Compute positions
        arm.state = state
        base, elbow, ee = arm.get_joint_positions()
        
        # Update arm
        link1_line.set_data([base[0], elbow[0]], [base[1], elbow[1]])
        link2_line.set_data([elbow[0], ee[0]], [elbow[1], ee[1]])
        base_point.set_data([base[0]], [base[1]])
        elbow_point.set_data([elbow[0]], [elbow[1]])
        ee_point.set_data([ee[0]], [ee[1]])
        
        # Update trail
        ee_trail_x.append(ee[0])
        ee_trail_y.append(ee[1])
        trail_line.set_data(ee_trail_x, ee_trail_y)
        
        # Update distance text
        distance = trajectory[frame]['distance']
        distance_text.set_text(f'Step: {frame}\nDistance: {distance:.4f} m')
        
        return link1_line, link2_line, base_point, elbow_point, ee_point, trail_line, distance_text
    
    # Create animation
    anim = animation.FuncAnimation(
        fig, animate, init_func=init,
        frames=len(trajectory), interval=interval,
        blit=True, repeat=True
    )
    
    if save_path:
        # Save as GIF
        writer = animation.PillowWriter(fps=20)
        anim.save(save_path, writer=writer)
        print(f"Animation saved to {save_path}")
    
    plt.show()
    
    return anim


def plot_performance_comparison(
    metrics_dict: Dict[str, List[float]],
    title: str = "Performance Comparison",
    save_path: Optional[str] = None
):
    """
    Plot performance comparison across different controllers.
    
    Args:
        metrics_dict: Dictionary mapping controller names to metric lists
        title: Plot title
        save_path: Path to save plot
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    controllers = list(metrics_dict.keys())
    x = np.arange(len(controllers))
    
    # Plot bars
    for i, controller in enumerate(controllers):
        values = metrics_dict[controller]
        ax.bar(i, np.mean(values), yerr=np.std(values), capsize=5,
               alpha=0.7, label=controller)
    
    ax.set_xticks(x)
    ax.set_xticklabels(controllers)
    ax.set_ylabel('Performance Metric')
    ax.set_title(title, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Performance comparison plot saved to {save_path}")
    
    plt.show()


def plot_control_signals(
    time_steps: np.ndarray,
    torques: np.ndarray,
    title: str = "Control Signals",
    save_path: Optional[str] = None
):
    """
    Plot control signals (torques) over time.
    
    Args:
        time_steps: Time steps array
        torques: Torques array of shape (n_steps, 2)
        title: Plot title
        save_path: Path to save plot
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    
    # Joint 1 torque
    ax1.plot(time_steps, torques[:, 0], 'b-', linewidth=2)
    ax1.axhline(y=10, color='r', linestyle='--', alpha=0.5, label='Max torque')
    ax1.axhline(y=-10, color='r', linestyle='--', alpha=0.5)
    ax1.set_ylabel('Torque τ₁ (Nm)', fontsize=11)
    ax1.set_title('Joint 1 Control Signal', fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # Joint 2 torque
    ax2.plot(time_steps, torques[:, 1], 'r-', linewidth=2)
    ax2.axhline(y=10, color='r', linestyle='--', alpha=0.5, label='Max torque')
    ax2.axhline(y=-10, color='r', linestyle='--', alpha=0.5)
    ax2.set_xlabel('Time Step', fontsize=11)
    ax2.set_ylabel('Torque τ₂ (Nm)', fontsize=11)
    ax2.set_title('Joint 2 Control Signal', fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    fig.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Control signals plot saved to {save_path}")
    
    plt.show()


def plot_workspace_coverage(
    end_effector_positions: List[np.ndarray],
    title: str = "Workspace Coverage",
    save_path: Optional[str] = None
):
    """
    Plot end effector positions to visualize workspace coverage.
    
    Args:
        end_effector_positions: List of [x, y] positions
        title: Plot title
        save_path: Path to save plot
    """
    fig, ax = plt.subplots(figsize=(8, 8))
    
    positions = np.array(end_effector_positions)
    
    # Scatter plot of positions
    ax.scatter(positions[:, 0], positions[:, 1], alpha=0.5, s=10, c='blue')
    
    # Draw workspace boundary
    circle = Circle((0, 0), 2.0, fill=False, linestyle='--', color='red', linewidth=2, label='Max reach')
    ax.add_patch(circle)
    
    ax.set_xlim(-2.5, 2.5)
    ax.set_ylim(-2.5, 2.5)
    ax.set_aspect('equal')
    ax.set_xlabel('X (m)', fontsize=12)
    ax.set_ylabel('Y (m)', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Workspace coverage plot saved to {save_path}")
    
    plt.show()


if __name__ == '__main__':
    # Demo: Create a simple trajectory and visualize
    print("Creating demonstration trajectory...")
    
    env = ArmControlEnvironment()
    obs = env.reset(target=np.array([1.5, 0.5]))
    
    from src.controllers.pid_controller import JointSpacePIDController
    controller = JointSpacePIDController()
    
    trajectory = []
    for step in range(100):
        state = obs['state']
        target_pos = obs['target_pos']
        
        # Compute control
        ik_result = env.arm.inverse_kinematics(target_pos[0], target_pos[1])
        if ik_result:
            target_angles = np.array(ik_result)
            torques = controller.compute(target_angles, state[:2], env.dt)
        else:
            torques = np.zeros(2)
        
        trajectory.append({
            'state': state.copy(),
            'distance': obs['distance_to_target']
        })
        
        obs, _, done, _ = env.step(torques)
        
        if done:
            break
    
    # Create animation
    create_arm_animation(trajectory, obs['target_pos'], 
                        title="PID Controller Demo",
                        save_path="demo_animation.gif")

