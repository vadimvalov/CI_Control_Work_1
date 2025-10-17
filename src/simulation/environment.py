"""
Simulation environment for robotic arm control experiments.
Provides a unified interface for running control experiments.
"""

import numpy as np
from typing import Tuple, Optional, Dict
from .robotic_arm import RoboticArm2DOF


class ArmControlEnvironment:
    """
    Environment for robotic arm control tasks.
    Supports both trajectory tracking and target reaching tasks.
    """
    
    def __init__(
        self,
        task_type: str = 'target_reaching',
        max_steps: int = 500,
        dt: float = 0.01
    ):
        """
        Initialize the environment.
        
        Args:
            task_type: 'target_reaching' or 'trajectory_tracking'
            max_steps: Maximum steps per episode
            dt: Simulation time step
        """
        self.task_type = task_type
        self.max_steps = max_steps
        self.dt = dt
        
        self.arm = RoboticArm2DOF(dt=dt)
        self.target = np.array([1.5, 0.5])  # Target position (x, y)
        self.trajectory = None
        self.step_count = 0
        
    def reset(self, target: Optional[np.ndarray] = None) -> Dict:
        """
        Reset the environment.
        
        Args:
            target: Target position [x, y] or None for random target
            
        Returns:
            Dictionary with state and target information
        """
        # Reset arm to random initial state
        self.arm.reset()
        
        # Set target
        if target is not None:
            self.target = np.array(target)
        else:
            # Random reachable target
            angle = np.random.uniform(0, 2 * np.pi)
            radius = np.random.uniform(0.5, 1.8)
            self.target = np.array([radius * np.cos(angle), radius * np.sin(angle)])
        
        self.step_count = 0
        
        return self._get_observation()
    
    def _get_observation(self) -> Dict:
        """Get current observation."""
        state = self.arm.get_state()
        ee_pos = np.array(self.arm.get_end_effector_position())
        
        obs = {
            'state': state,
            'end_effector_pos': ee_pos,
            'target_pos': self.target.copy(),
            'error': self.target - ee_pos,
            'distance_to_target': np.linalg.norm(self.target - ee_pos)
        }
        
        return obs
    
    def step(self, torques: np.ndarray) -> Tuple[Dict, float, bool, Dict]:
        """
        Execute one step in the environment.
        
        Args:
            torques: Control torques [τ1, τ2]
            
        Returns:
            (observation, reward, done, info)
        """
        # Simulate arm dynamics
        state, control_reward, unstable = self.arm.step(torques)
        
        # Get observation
        obs = self._get_observation()
        
        # Compute reward
        reward = self._compute_reward(obs, torques)
        
        # Check termination
        self.step_count += 1
        done = unstable or self.step_count >= self.max_steps
        
        # Additional info
        info = {
            'step': self.step_count,
            'unstable': unstable,
            'success': obs['distance_to_target'] < 0.05
        }
        
        return obs, reward, done, info
    
    def _compute_reward(self, obs: Dict, torques: np.ndarray) -> float:
        """Compute reward for current state."""
        # Distance to target (negative reward)
        distance_reward = -obs['distance_to_target']
        
        # Control effort penalty
        control_penalty = -0.01 * np.sum(torques**2)
        
        # Velocity penalty (encourage smoothness)
        velocities = obs['state'][2:]
        velocity_penalty = -0.001 * np.sum(velocities**2)
        
        # Success bonus
        success_bonus = 10.0 if obs['distance_to_target'] < 0.05 else 0.0
        
        total_reward = distance_reward + control_penalty + velocity_penalty + success_bonus
        
        return total_reward
    
    def render(self, ax=None):
        """Render the current state (requires matplotlib)."""
        import matplotlib.pyplot as plt
        
        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 8))
        
        # Get joint positions
        base, elbow, end_eff = self.arm.get_joint_positions()
        
        # Draw arm
        ax.plot([base[0], elbow[0]], [base[1], elbow[1]], 'b-', linewidth=3, label='Link 1')
        ax.plot([elbow[0], end_eff[0]], [elbow[1], end_eff[1]], 'r-', linewidth=3, label='Link 2')
        
        # Draw joints
        ax.plot(base[0], base[1], 'ko', markersize=10)
        ax.plot(elbow[0], elbow[1], 'go', markersize=8)
        ax.plot(end_eff[0], end_eff[1], 'ro', markersize=8, label='End Effector')
        
        # Draw target
        ax.plot(self.target[0], self.target[1], 'r*', markersize=20, label='Target')
        
        # Draw workspace circle
        max_reach = self.arm.l1 + self.arm.l2
        circle = plt.Circle((0, 0), max_reach, fill=False, linestyle='--', color='gray')
        ax.add_patch(circle)
        
        ax.set_xlim(-2.5, 2.5)
        ax.set_ylim(-2.5, 2.5)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.legend()
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_title('2-DOF Robotic Arm')
        
        return ax

