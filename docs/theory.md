# Neural Networks in Control Systems: Theory and Fundamentals

## Table of Contents

1. [Introduction](#introduction)
2. [Neural Network Fundamentals](#neural-network-fundamentals)
3. [Neural Network Architectures](#neural-network-architectures)
4. [Control Systems Background](#control-systems-background)
5. [Neural Networks for Control](#neural-networks-for-control)
6. [Robotic Arm Dynamics](#robotic-arm-dynamics)
7. [Training Methods](#training-methods)

---

## Introduction

This document provides a comprehensive overview of the theoretical foundations underlying the use of neural networks in control systems, specifically for robotic arm control.

### Motivation

Traditional control methods like PID controllers work well for simple systems but face challenges with:

- **Non-linear dynamics**: Many real-world systems exhibit complex non-linearities
- **Parameter tuning**: Requires extensive manual tuning and system knowledge
- **Adaptability**: Limited ability to adapt to changing conditions
- **Model dependency**: Often require accurate mathematical models

Neural networks offer potential solutions to these challenges through their ability to:

- Learn complex, non-linear mappings from data
- Adapt to different operating conditions
- Function without explicit mathematical models

---

## Neural Network Fundamentals

### Artificial Neurons

An artificial neuron is a computational unit that:

1. **Receives inputs**: \( x_1, x_2, ..., x_n \)
2. **Applies weights**: Each input is multiplied by a weight \( w_i \)
3. **Sums weighted inputs**: \( z = \sum\_{i=1}^{n} w_i x_i + b \) (where \( b \) is the bias)
4. **Applies activation function**: \( y = f(z) \)

### Common Activation Functions

**ReLU (Rectified Linear Unit)**:
\[
f(x) = \max(0, x)
\]

- Advantages: Computationally efficient, helps avoid vanishing gradients
- Disadvantages: Can suffer from "dying ReLU" problem

**Tanh (Hyperbolic Tangent)**:
\[
f(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}}
\]

- Advantages: Zero-centered output, smooth gradient
- Range: [-1, 1]

**Sigmoid**:
\[
f(x) = \frac{1}{1 + e^{-x}}
\]

- Advantages: Smooth, differentiable
- Range: [0, 1]
- Disadvantages: Prone to vanishing gradients

### Feedforward Neural Networks

A feedforward neural network consists of:

- **Input layer**: Receives input features
- **Hidden layers**: Intermediate layers that learn representations
- **Output layer**: Produces predictions

**Universal Approximation Theorem**: A feedforward network with a single hidden layer containing a finite number of neurons can approximate any continuous function on a compact subset of \(\mathbb{R}^n\), given appropriate activation functions.

### Backpropagation

Learning occurs through **backpropagation**:

1. **Forward pass**: Compute predictions
2. **Loss computation**: Measure error using loss function (e.g., MSE)
3. **Backward pass**: Compute gradients using chain rule
4. **Parameter update**: Adjust weights to minimize loss

\[
w*{new} = w*{old} - \eta \frac{\partial L}{\partial w}
\]

where \(\eta\) is the learning rate and \(L\) is the loss function.

---

## Neural Network Architectures

### 1. Feedforward Networks

**Architecture**:

```
Input → Hidden Layer 1 → Hidden Layer 2 → ... → Output
```

**Advantages**:

- Simple to implement and train
- Fast inference
- Good for static mappings

**Use case**: Mapping current state and target to control signals

### 2. Residual Networks (ResNets)

**Key Innovation**: Skip connections that allow gradients to flow directly through the network.

**Residual Block**:
\[
y = F(x) + x
\]

where \(F(x)\) is the learned residual mapping.

**Advantages**:

- Enables training of very deep networks
- Better gradient flow
- Improved performance on complex tasks

### 3. Recurrent Networks (RNN/LSTM)

**LSTM (Long Short-Term Memory)** networks maintain:

- **Cell state** \(C_t\): Long-term memory
- **Hidden state** \(h_t\): Short-term memory

**Gates**:

1. **Forget gate**: \( f*t = \sigma(W_f \cdot [h*{t-1}, x_t] + b_f) \)
2. **Input gate**: \( i*t = \sigma(W_i \cdot [h*{t-1}, x_t] + b_i) \)
3. **Output gate**: \( o*t = \sigma(W_o \cdot [h*{t-1}, x_t] + b_o) \)

**Advantages**:

- Can learn temporal dependencies
- Suitable for sequence-based control
- Can maintain context over time

---

## Control Systems Background

### Classical Control

**PID Controller**:
\[
u(t) = K_p e(t) + K_i \int_0^t e(\tau) d\tau + K_d \frac{de(t)}{dt}
\]

where:

- \(e(t)\): Error signal (setpoint - measurement)
- \(K_p\): Proportional gain
- \(K_i\): Integral gain
- \(K_d\): Derivative gain

**Components**:

- **Proportional (P)**: Responds to current error
- **Integral (I)**: Eliminates steady-state error
- **Derivative (D)**: Anticipates future error

**Limitations**:

- Linear controller (limited for non-linear systems)
- Manual tuning required
- Fixed gains (no adaptation)

### State-Space Representation

A dynamical system can be represented as:

\[
\dot{x} = f(x, u)
\]
\[
y = h(x)
\]

where:

- \(x\): State vector
- \(u\): Control input
- \(y\): Output

---

## Neural Networks for Control

### Control Paradigms

#### 1. **Supervised Learning (Imitation Learning)**

Learn control policy from expert demonstrations:

\[
\pi*{NN}(s) \approx \pi*{expert}(s)
\]

**Process**:

1. Collect data: \((s_i, a_i)\) pairs from expert
2. Train network: Minimize \(L = \sum*i ||a_i - \pi*{NN}(s_i)||^2\)
3. Deploy learned policy

**Advantages**:

- Fast training
- Guaranteed safe behavior (if expert is safe)
- No reward engineering needed

**Disadvantages**:

- Limited by expert performance
- Distribution mismatch issues

#### 2. **Reinforcement Learning**

Learn through interaction with environment:

\[
\max*\pi \mathbb{E}*{\tau \sim \pi}[\sum_t \gamma^t r_t]
\]

**Approaches**:

- **Value-based**: Learn Q-function (DQN, DDPG)
- **Policy-based**: Directly learn policy (REINFORCE, PPO)
- **Actor-Critic**: Combine both approaches

#### 3. **Model-Based Control**

Learn system dynamics model:

\[
\hat{x}_{t+1} = f_{NN}(x_t, u_t)
\]

Then use model for planning or control.

### Our Approach: Imitation Learning

We use **behavioral cloning** to learn from PID controller demonstrations:

**Input**: \([θ_1, θ_2, \dot{θ}_1, \dot{θ}_2, x_{target}, y_{target}]\)

**Output**: \([τ_1, τ_2]\)

**Loss Function**:
\[
L = \frac{1}{N} \sum\_{i=1}^{N} ||τ_i^{expert} - τ_i^{NN}||^2
\]

---

## Robotic Arm Dynamics

### 2-DOF Planar Arm

Our system consists of a 2-degree-of-freedom planar robotic arm.

**State Variables**:

- Joint angles: \(θ_1, θ_2\)
- Joint velocities: \(\dot{θ}\_1, \dot{θ}\_2\)

**Control Inputs**:

- Joint torques: \(τ_1, τ_2\)

### Forward Kinematics

Compute end-effector position from joint angles:

\[
x = l_1 \cos(θ_1) + l_2 \cos(θ_1 + θ_2)
\]
\[
y = l_1 \sin(θ_1) + l_2 \sin(θ_1 + θ_2)
\]

where \(l_1, l_2\) are link lengths.

### Inverse Kinematics

Compute joint angles from desired end-effector position:

Using the law of cosines:
\[
\cos(θ_2) = \frac{x^2 + y^2 - l_1^2 - l_2^2}{2 l_1 l_2}
\]

\[
θ_2 = \arccos\left(\frac{x^2 + y^2 - l_1^2 - l_2^2}{2 l_1 l_2}\right)
\]

\[
θ_1 = \arctan2(y, x) - \arctan2(l_2 \sin(θ_2), l_1 + l_2 \cos(θ_2))
\]

### Dynamics (Euler-Lagrange)

The manipulator equation:

\[
M(θ)\ddot{θ} + C(θ, \dot{θ})\dot{θ} + G(θ) = τ
\]

where:

- \(M(θ)\): Inertia matrix
- \(C(θ, \dot{θ})\): Coriolis and centrifugal terms
- \(G(θ)\): Gravity terms
- \(τ\): Applied torques

**Inertia Matrix**:
\[
M = \begin{bmatrix}
m*{11} & m*{12} \\
m*{21} & m*{22}
\end{bmatrix}
\]

where the terms depend on link masses, lengths, and joint angles.

### Jacobian

Maps joint velocities to end-effector velocities:

\[
\begin{bmatrix} \dot{x} \\ \dot{y} \end{bmatrix} = J(θ) \begin{bmatrix} \dot{θ}\_1 \\ \dot{θ}\_2 \end{bmatrix}
\]

\[
J = \begin{bmatrix}
-l_1 \sin(θ_1) - l_2 \sin(θ_1 + θ_2) & -l_2 \sin(θ_1 + θ_2) \\
l_1 \cos(θ_1) + l_2 \cos(θ_1 + θ_2) & l_2 \cos(θ_1 + θ_2)
\end{bmatrix}
\]

---

## Training Methods

### Data Generation

**Expert Demonstrations**:

1. PID controller tracks random targets
2. Record states, targets, and control actions
3. Generate diverse scenarios

**Data Augmentation**:

- Add small noise to states
- Ensures robustness
- Increases dataset size

### Training Process

1. **Data Preprocessing**: Normalize inputs/outputs
2. **Train/Validation Split**: Typically 80/20
3. **Batch Training**: Mini-batch gradient descent
4. **Regularization**: Weight decay, dropout (optional)
5. **Early Stopping**: Prevent overfitting
6. **Learning Rate Scheduling**: Reduce LR when validation loss plateaus

### Loss Function

**Mean Squared Error (MSE)**:
\[
L = \frac{1}{N} \sum\_{i=1}^{N} ||τ_i^{target} - τ_i^{predicted}||^2
\]

### Optimization

**Adam Optimizer**:

- Adaptive learning rates for each parameter
- Combines momentum and RMSProp
- Generally works well for neural network training

**Gradient Clipping**:

- Prevents exploding gradients
- Clip gradients to maximum norm

---

## Summary

Neural networks offer powerful tools for control systems:

**Key Advantages**:

1. Can learn complex, non-linear control policies
2. Adapt to system variations
3. No explicit model required
4. Can leverage large datasets

**Challenges**:

1. Require substantial training data
2. Black-box nature (interpretability)
3. Generalization to unseen scenarios
4. Safety verification difficult

**Best Practices**:

1. Start with expert demonstrations (imitation learning)
2. Use appropriate architectures (feedforward, residual, or recurrent)
3. Regularize and validate carefully
4. Compare with traditional baselines
5. Test thoroughly before deployment

---

## References

1. Goodfellow, I., Bengio, Y., & Courville, A. (2016). _Deep Learning_. MIT Press.
2. Sutton, R. S., & Barto, A. G. (2018). _Reinforcement Learning: An Introduction_. MIT Press.
3. Spong, M. W., Hutchinson, S., & Vidyasagar, M. (2020). _Robot Modeling and Control_. Wiley.
4. Levine, S., et al. (2016). "End-to-End Training of Deep Visuomotor Policies." _Journal of Machine Learning Research_.
5. Pomerleau, D. A. (1988). "ALVINN: An Autonomous Land Vehicle in a Neural Network." _NIPS_.
