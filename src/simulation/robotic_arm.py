"""
Robotic Arm Simulation with 2 Degrees of Freedom (2-DOF)
This module implements the physics and kinematics of a planar 2-DOF robotic arm.
"""

import numpy as np
from typing import Tuple, Optional


class RoboticArm2DOF:
    """
    A 2-DOF planar robotic arm with realistic physics simulation.
    
    The arm consists of two links connected by revolute joints.
    Joint 1 connects the base to link 1, and joint 2 connects link 1 to link 2.
    
    State representation: [θ1, θ2, θ̇1, θ̇2]
    Control input: [τ1, τ2] (torques at each joint)
    """
    
    def __init__(
        self,
        link_lengths: Tuple[float, float] = (1.0, 1.0),
        link_masses: Tuple[float, float] = (1.0, 1.0),
        damping: float = 0.1,
        dt: float = 0.01,
        gravity: float = 9.81
    ):
        """
        Initialize the robotic arm.
        
        Args:
            link_lengths: Lengths of link 1 and link 2 (meters)
            link_masses: Masses of link 1 and link 2 (kg)
            damping: Damping coefficient for joints
            dt: Simulation time step (seconds)
            gravity: Gravitational acceleration (m/s²)
        """
        self.l1, self.l2 = link_lengths
        self.m1, self.m2 = link_masses
        self.damping = damping
        self.dt = dt
        self.g = gravity
        
        # Moment of inertia for uniform rods (I = 1/3 * m * l²)
        self.I1 = (1/3) * self.m1 * self.l1**2
        self.I2 = (1/3) * self.m2 * self.l2**2
        
        # State: [theta1, theta2, theta1_dot, theta2_dot]
        self.state = np.array([0.0, 0.0, 0.0, 0.0])
        
        # Limits
        self.max_torque = 10.0  # Maximum torque per joint
        self.angle_limits = (-np.pi, np.pi)  # Joint angle limits
        
    def reset(self, initial_state: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Reset the arm to initial state.
        
        Args:
            initial_state: Initial state [θ1, θ2, θ̇1, θ̇2]. If None, random state.
            
        Returns:
            Initial state
        """
        if initial_state is not None:
            self.state = np.array(initial_state, dtype=float)
        else:
            # Random initial angles, zero velocities
            self.state = np.array([
                np.random.uniform(-np.pi/2, np.pi/2),
                np.random.uniform(-np.pi/2, np.pi/2),
                0.0,
                0.0
            ])
        return self.state.copy()
    
    def get_state(self) -> np.ndarray:
        """Get current state."""
        return self.state.copy()
    
    def get_end_effector_position(self) -> Tuple[float, float]:
        """
        Calculate the end effector (tip) position in Cartesian coordinates.
        
        Returns:
            (x, y) position of the end effector
        """
        theta1, theta2 = self.state[0], self.state[1]
        
        # Forward kinematics
        x = self.l1 * np.cos(theta1) + self.l2 * np.cos(theta1 + theta2)
        y = self.l1 * np.sin(theta1) + self.l2 * np.sin(theta1 + theta2)
        
        return x, y
    
    def get_joint_positions(self) -> Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]:
        """
        Get positions of base, elbow, and end effector.
        
        Returns:
            (base_pos, elbow_pos, end_effector_pos)
        """
        theta1, theta2 = self.state[0], self.state[1]
        
        base = (0.0, 0.0)
        elbow = (self.l1 * np.cos(theta1), self.l1 * np.sin(theta1))
        end_eff = self.get_end_effector_position()
        
        return base, elbow, end_eff
    
    def inverse_kinematics(self, target_x: float, target_y: float) -> Optional[Tuple[float, float]]:
        """
        Calculate joint angles to reach target position (analytical IK for 2-DOF).
        
        Args:
            target_x: Target x coordinate
            target_y: Target y coordinate
            
        Returns:
            (theta1, theta2) or None if target is unreachable
        """
        r = np.sqrt(target_x**2 + target_y**2)
        
        # Check if target is reachable
        if r > (self.l1 + self.l2) or r < abs(self.l1 - self.l2):
            return None
        
        # Law of cosines
        cos_theta2 = (r**2 - self.l1**2 - self.l2**2) / (2 * self.l1 * self.l2)
        cos_theta2 = np.clip(cos_theta2, -1.0, 1.0)
        
        # Elbow up configuration
        theta2 = np.arccos(cos_theta2)
        
        # Calculate theta1
        alpha = np.arctan2(target_y, target_x)
        beta = np.arctan2(self.l2 * np.sin(theta2), self.l1 + self.l2 * np.cos(theta2))
        theta1 = alpha - beta
        
        return theta1, theta2
    
    def _compute_dynamics(self, torques: np.ndarray) -> np.ndarray:
        """
        Compute the dynamics using the manipulator equation:
        M(θ)θ̈ + C(θ,θ̇)θ̇ + G(θ) = τ
        
        Args:
            torques: Applied torques [τ1, τ2]
            
        Returns:
            Angular accelerations [θ̈1, θ̈2]
        """
        theta1, theta2, theta1_dot, theta2_dot = self.state
        tau1, tau2 = torques
        
        # Inertia matrix M(θ)
        m11 = self.I1 + self.I2 + self.m2 * self.l1**2 + 2 * self.m2 * self.l1 * (self.l2/2) * np.cos(theta2)
        m12 = self.I2 + self.m2 * self.l1 * (self.l2/2) * np.cos(theta2)
        m21 = m12
        m22 = self.I2
        
        M = np.array([[m11, m12],
                      [m21, m22]])
        
        # Coriolis and centrifugal matrix C(θ,θ̇)
        h = -self.m2 * self.l1 * (self.l2/2) * np.sin(theta2)
        c1 = h * theta2_dot * (2 * theta1_dot + theta2_dot)
        c2 = -h * theta1_dot**2
        
        C = np.array([c1, c2])
        
        # Gravity vector G(θ)
        g1 = (self.m1 * (self.l1/2) + self.m2 * self.l1) * self.g * np.cos(theta1) + \
             self.m2 * (self.l2/2) * self.g * np.cos(theta1 + theta2)
        g2 = self.m2 * (self.l2/2) * self.g * np.cos(theta1 + theta2)
        
        G = np.array([g1, g2])
        
        # Damping term
        D = self.damping * np.array([theta1_dot, theta2_dot])
        
        # Solve for acceleration: θ̈ = M^(-1)(τ - C - G - D)
        tau = np.array([tau1, tau2])
        theta_ddot = np.linalg.solve(M, tau - C - G - D)
        
        return theta_ddot
    
    def step(self, torques: np.ndarray) -> Tuple[np.ndarray, float, bool]:
        """
        Simulate one time step with given control torques.
        
        Args:
            torques: Control torques [τ1, τ2]
            
        Returns:
            (new_state, reward, done)
        """
        # Clip torques to limits
        torques = np.clip(torques, -self.max_torque, self.max_torque)
        
        # Compute accelerations
        theta_ddot = self._compute_dynamics(torques)
        
        # Euler integration
        theta1, theta2, theta1_dot, theta2_dot = self.state
        
        # Update velocities
        theta1_dot_new = theta1_dot + theta_ddot[0] * self.dt
        theta2_dot_new = theta2_dot + theta_ddot[1] * self.dt
        
        # Update positions
        theta1_new = theta1 + theta1_dot_new * self.dt
        theta2_new = theta2 + theta2_dot_new * self.dt
        
        # Wrap angles to [-π, π]
        theta1_new = np.arctan2(np.sin(theta1_new), np.cos(theta1_new))
        theta2_new = np.arctan2(np.sin(theta2_new), np.cos(theta2_new))
        
        # Update state
        self.state = np.array([theta1_new, theta2_new, theta1_dot_new, theta2_dot_new])
        
        # Check if simulation should terminate (safety limits)
        done = False
        if abs(theta1_dot_new) > 10.0 or abs(theta2_dot_new) > 10.0:
            done = True  # Velocities too high, unstable
        
        # Simple reward based on control effort (for RL applications)
        reward = -np.sum(torques**2) * 0.001
        
        return self.state.copy(), reward, done
    
    def get_info(self) -> dict:
        """Get additional information about the current state."""
        x, y = self.get_end_effector_position()
        base, elbow, end_eff = self.get_joint_positions()
        
        return {
            'end_effector_pos': (x, y),
            'joint_positions': {'base': base, 'elbow': elbow, 'end_effector': end_eff},
            'kinetic_energy': self._compute_kinetic_energy(),
            'potential_energy': self._compute_potential_energy()
        }
    
    def _compute_kinetic_energy(self) -> float:
        """Compute total kinetic energy."""
        theta1_dot, theta2_dot = self.state[2], self.state[3]
        KE = 0.5 * self.m1 * (self.l1/2 * theta1_dot)**2 + \
             0.5 * self.m2 * ((self.l1 * theta1_dot)**2 + 
                              ((self.l2/2) * (theta1_dot + theta2_dot))**2)
        return KE
    
    def _compute_potential_energy(self) -> float:
        """Compute total potential energy."""
        theta1, theta2 = self.state[0], self.state[1]
        PE = self.m1 * self.g * (self.l1/2) * np.sin(theta1) + \
             self.m2 * self.g * (self.l1 * np.sin(theta1) + 
                                  (self.l2/2) * np.sin(theta1 + theta2))
        return PE


