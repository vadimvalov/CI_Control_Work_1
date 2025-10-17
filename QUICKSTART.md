# Quick Start Guide

This guide will help you get started with the Neural Network Control System project quickly.

## Installation

```bash
# Install dependencies
pip install -r requirements.txt
```

## Basic Usage

### 1. Test the Simulation

First, let's test the robotic arm simulation:

```python
from src.simulation.robotic_arm import RoboticArm2DOF
import numpy as np

# Create arm
arm = RoboticArm2DOF()

# Reset to initial state
state = arm.reset()
print(f"Initial state: {state}")

# Apply some torques and simulate
torques = np.array([1.0, 0.5])
new_state, reward, done = arm.step(torques)
print(f"New state: {new_state}")

# Get end effector position
x, y = arm.get_end_effector_position()
print(f"End effector at: ({x:.3f}, {y:.3f})")
```

### 2. Test PID Controller

```python
from src.simulation.environment import ArmControlEnvironment
from src.controllers.pid_controller import JointSpacePIDController
import numpy as np

# Create environment and controller
env = ArmControlEnvironment()
controller = JointSpacePIDController()

# Reset environment
obs = env.reset(target=np.array([1.5, 0.5]))
controller.reset()

# Run control loop
for step in range(100):
    # Get current state
    current_state = obs['state']
    target_pos = obs['target_pos']

    # Compute target joint angles (inverse kinematics)
    ik_result = env.arm.inverse_kinematics(target_pos[0], target_pos[1])
    if ik_result:
        target_angles = np.array(ik_result)
        torques = controller.compute(target_angles, current_state[:2], env.dt)
    else:
        torques = np.zeros(2)

    # Step simulation
    obs, reward, done, info = env.step(torques)

    print(f"Step {step}: Distance = {obs['distance_to_target']:.4f} m")

    if info['success']:
        print(f"✓ Target reached in {step} steps!")
        break
```

### 3. Train Neural Network Controller

Train the neural network using expert demonstrations:

```bash
python experiments/train_nn.py
```

This will:

- Generate expert demonstrations using PID controller
- Train a deep residual neural network
- Save the trained model to `models/nn_controller/`
- Create training plots

Expected output:

```
==============================================================
Neural Network Controller Training
==============================================================

Configuration:
  num_episodes: 200
  max_steps_per_episode: 200
  ...

Generating Expert Demonstrations...
Episode 10/200, Success rate: 95.0%
...

Training Neural Network...
Epoch [5/150] Train Loss: 0.0123 Val Loss: 0.0145 LR: 0.001000
...

Training Complete!
```

### 4. Evaluate Controllers

Compare PID and neural network controllers:

```bash
python experiments/evaluate.py
```

This will:

- Evaluate both controllers on 50 random targets
- Generate trajectory visualizations
- Save results to `results/`

### 5. Generate Comparison Plots

Create detailed comparison analysis:

```bash
python experiments/compare.py
```

This will generate:

- Performance metric comparisons
- Distribution plots
- Statistical analysis table

## Project Structure Overview

```
Control_Work/
├── src/                          # Source code
│   ├── simulation/               # Robotic arm simulation
│   │   ├── robotic_arm.py       # Arm dynamics
│   │   └── environment.py       # Control environment
│   ├── controllers/              # Controllers
│   │   ├── pid_controller.py    # PID implementation
│   │   └── nn_controller.py     # NN wrapper
│   ├── models/                   # Neural network models
│   │   └── neural_network.py    # NN architectures
│   └── training/                 # Training utilities
│       ├── dataset.py           # Data generation
│       └── trainer.py           # Training loop
├── experiments/                  # Experiment scripts
│   ├── train_nn.py              # Train NN controller
│   ├── evaluate.py              # Evaluate controllers
│   └── compare.py               # Compare performance
├── analysis/                     # Analysis tools
│   └── visualize.py             # Visualization utilities
└── docs/                         # Documentation
    ├── theory.md                # Theory and fundamentals
    └── results.md               # Experimental results
```

## Key Concepts

### Robotic Arm

- 2 degrees of freedom (2-DOF)
- Planar manipulator
- State: [θ₁, θ₂, θ̇₁, θ̇₂]
- Control: [τ₁, τ₂]

### Controllers

**PID Controller**:

- Traditional control approach
- Requires inverse kinematics
- Tuned gains: Kp, Ki, Kd

**Neural Network Controller**:

- Deep learning approach
- Direct state-to-action mapping
- Learned from PID demonstrations

### Task

- Move end effector to target position
- Success: distance < 0.05 m
- Episode length: max 200 steps

## Customization

### Modify Arm Parameters

```python
from src.simulation.robotic_arm import RoboticArm2DOF

arm = RoboticArm2DOF(
    link_lengths=(1.5, 1.0),     # Custom link lengths
    link_masses=(2.0, 1.5),      # Custom masses
    damping=0.2,                 # Higher damping
    dt=0.01                      # Time step
)
```

### Modify PID Gains

```python
from src.controllers.pid_controller import JointSpacePIDController

controller = JointSpacePIDController(
    kp=(25.0, 20.0),  # Proportional gains
    ki=(0.2, 0.2),    # Integral gains
    kd=(8.0, 5.0)     # Derivative gains
)
```

### Modify Neural Network Architecture

Edit `experiments/train_nn.py`:

```python
# Change to feedforward network
config['model_type'] = 'feedforward'

# Or modify architecture parameters
model = DeepResidualController(
    input_dim=6,
    hidden_dim=256,              # Larger network
    num_residual_blocks=8,       # Deeper network
    output_dim=2
)
```

## Troubleshooting

### Training Issues

**Problem**: Training loss not decreasing

**Solutions**:

- Increase number of expert demonstrations
- Try different learning rates
- Check data quality (run PID controller manually)
- Increase network capacity

**Problem**: Validation loss increasing (overfitting)

**Solutions**:

- Add more training data
- Increase weight decay
- Use data augmentation
- Reduce network size

### Controller Performance Issues

**Problem**: NN controller performs poorly

**Solutions**:

- Train longer (more epochs)
- Generate more diverse training data
- Check that model loaded correctly
- Verify normalization is consistent

**Problem**: PID controller oscillates

**Solutions**:

- Reduce proportional gain (Kp)
- Increase derivative gain (Kd)
- Reduce integral gain (Ki)

## Next Steps

1. **Read the theory**: See `docs/theory.md` for neural network fundamentals
2. **Analyze results**: See `docs/results.md` for performance analysis
3. **Experiment**: Try different architectures, hyperparameters, or tasks
4. **Extend**: Add disturbances, obstacles, or trajectory tracking

## Getting Help

- Check documentation in `docs/`
- Review code comments for implementation details
- Examine example scripts in `experiments/`

## Tips

1. **Start simple**: Run PID controller first to verify simulation
2. **Visualize**: Use plotting functions to understand behavior
3. **Iterate**: Train multiple models with different hyperparameters
4. **Compare**: Always benchmark against PID baseline
5. **Document**: Keep notes on what works and what doesn't

Happy experimenting! 🤖
