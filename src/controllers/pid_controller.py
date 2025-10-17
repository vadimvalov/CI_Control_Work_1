"""
Traditional PID Controller for robotic arm control.
Implements independent PID control for each joint.
"""

import numpy as np
from typing import Tuple, Optional


class PIDController:
    """
    PID (Proportional-Integral-Derivative) controller.
    
    Control law: u(t) = Kp*e(t) + Ki*∫e(t)dt + Kd*de(t)/dt
    where e(t) is the error signal.
    """
    
    def __init__(
        self,
        kp: float = 1.0,
        ki: float = 0.0,
        kd: float = 0.0,
        output_limits: Tuple[float, float] = (-10.0, 10.0),
        integral_limits: Tuple[float, float] = (-1.0, 1.0)
    ):
        """
        Initialize PID controller.
        
        Args:
            kp: Proportional gain
            ki: Integral gain
            kd: Derivative gain
            output_limits: Min and max output values
            integral_limits: Anti-windup limits for integral term
        """
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.output_limits = output_limits
        self.integral_limits = integral_limits
        
        self.integral = 0.0
        self.previous_error = 0.0
        self.dt = 0.01  # Default timestep
        
    def reset(self):
        """Reset controller state."""
        self.integral = 0.0
        self.previous_error = 0.0
        
    def compute(self, error: float, dt: Optional[float] = None) -> float:
        """
        Compute control output.
        
        Args:
            error: Current error (setpoint - measurement)
            dt: Time step (uses default if None)
            
        Returns:
            Control signal
        """
        if dt is not None:
            self.dt = dt
        
        # Proportional term
        p_term = self.kp * error
        
        # Integral term with anti-windup
        self.integral += error * self.dt
        self.integral = np.clip(self.integral, self.integral_limits[0], self.integral_limits[1])
        i_term = self.ki * self.integral
        
        # Derivative term
        derivative = (error - self.previous_error) / self.dt if self.dt > 0 else 0.0
        d_term = self.kd * derivative
        
        # Total control signal
        output = p_term + i_term + d_term
        output = np.clip(output, self.output_limits[0], self.output_limits[1])
        
        # Update state
        self.previous_error = error
        
        return output


class JointSpacePIDController:
    """
    Joint-space PID controller for 2-DOF robotic arm.
    Controls each joint independently with separate PID controllers.
    """
    
    def __init__(
        self,
        kp: Tuple[float, float] = (20.0, 15.0),
        ki: Tuple[float, float] = (0.1, 0.1),
        kd: Tuple[float, float] = (5.0, 3.0),
        output_limits: float = 10.0
    ):
        """
        Initialize joint-space PID controller.
        
        Args:
            kp: Proportional gains for [joint1, joint2]
            ki: Integral gains for [joint1, joint2]
            kd: Derivative gains for [joint1, joint2]
            output_limits: Maximum torque magnitude
        """
        self.pid1 = PIDController(
            kp=kp[0], ki=ki[0], kd=kd[0],
            output_limits=(-output_limits, output_limits)
        )
        self.pid2 = PIDController(
            kp=kp[1], ki=ki[1], kd=kd[1],
            output_limits=(-output_limits, output_limits)
        )
        
    def reset(self):
        """Reset both PID controllers."""
        self.pid1.reset()
        self.pid2.reset()
        
    def compute(
        self,
        target_angles: np.ndarray,
        current_angles: np.ndarray,
        dt: float = 0.01
    ) -> np.ndarray:
        """
        Compute control torques.
        
        Args:
            target_angles: Desired joint angles [θ1, θ2]
            current_angles: Current joint angles [θ1, θ2]
            dt: Time step
            
        Returns:
            Control torques [τ1, τ2]
        """
        # Compute angular errors
        error1 = self._angle_difference(target_angles[0], current_angles[0])
        error2 = self._angle_difference(target_angles[1], current_angles[1])
        
        # Compute control signals
        tau1 = self.pid1.compute(error1, dt)
        tau2 = self.pid2.compute(error2, dt)
        
        return np.array([tau1, tau2])
    
    @staticmethod
    def _angle_difference(target: float, current: float) -> float:
        """
        Compute shortest angular difference between target and current angle.
        Handles wraparound at ±π.
        """
        diff = target - current
        # Normalize to [-π, π]
        diff = np.arctan2(np.sin(diff), np.cos(diff))
        return diff


class TaskSpacePIDController:
    """
    Task-space (Cartesian) PID controller for robotic arm.
    Controls end-effector position in Cartesian space.
    """
    
    def __init__(
        self,
        kp: Tuple[float, float] = (50.0, 50.0),
        ki: Tuple[float, float] = (0.5, 0.5),
        kd: Tuple[float, float] = (10.0, 10.0),
        output_limits: float = 10.0
    ):
        """
        Initialize task-space PID controller.
        
        Args:
            kp: Proportional gains for [x, y]
            ki: Integral gains for [x, y]
            kd: Derivative gains for [x, y]
            output_limits: Maximum torque magnitude
        """
        self.pid_x = PIDController(
            kp=kp[0], ki=ki[0], kd=kd[0],
            output_limits=(-output_limits, output_limits)
        )
        self.pid_y = PIDController(
            kp=kp[1], ki=ki[1], kd=kd[1],
            output_limits=(-output_limits, output_limits)
        )
        
    def reset(self):
        """Reset both PID controllers."""
        self.pid_x.reset()
        self.pid_y.reset()
        
    def compute(
        self,
        target_pos: np.ndarray,
        current_pos: np.ndarray,
        jacobian: np.ndarray,
        dt: float = 0.01
    ) -> np.ndarray:
        """
        Compute control torques using Jacobian transpose method.
        
        Args:
            target_pos: Desired end-effector position [x, y]
            current_pos: Current end-effector position [x, y]
            jacobian: Jacobian matrix (2x2) mapping joint velocities to end-effector velocities
            dt: Time step
            
        Returns:
            Control torques [τ1, τ2]
        """
        # Compute position errors
        error_x = target_pos[0] - current_pos[0]
        error_y = target_pos[1] - current_pos[1]
        
        # Compute forces in task space
        fx = self.pid_x.compute(error_x, dt)
        fy = self.pid_y.compute(error_y, dt)
        
        task_force = np.array([fx, fy])
        
        # Map to joint torques using Jacobian transpose
        # τ = J^T * F
        torques = jacobian.T @ task_force
        
        # Clip to limits
        torques = np.clip(torques, -10.0, 10.0)
        
        return torques
    
    @staticmethod
    def compute_jacobian(theta1: float, theta2: float, l1: float, l2: float) -> np.ndarray:
        """
        Compute the Jacobian matrix for the 2-DOF arm.
        
        J = [∂x/∂θ1  ∂x/∂θ2]
            [∂y/∂θ1  ∂y/∂θ2]
        
        Args:
            theta1: Joint 1 angle
            theta2: Joint 2 angle
            l1: Link 1 length
            l2: Link 2 length
            
        Returns:
            2x2 Jacobian matrix
        """
        j11 = -l1 * np.sin(theta1) - l2 * np.sin(theta1 + theta2)
        j12 = -l2 * np.sin(theta1 + theta2)
        j21 = l1 * np.cos(theta1) + l2 * np.cos(theta1 + theta2)
        j22 = l2 * np.cos(theta1 + theta2)
        
        return np.array([[j11, j12],
                        [j21, j22]])

