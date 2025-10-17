# Neural Network Control Systems for Robotic Arms

## Overview
This project explores the application of neural networks in controlling a simulated 2-DOF (Degree of Freedom) robotic arm. It compares neural network-based control with traditional PID control methods.

## Project Structure
```
Control_Work/
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
├── src/
│   ├── simulation/
│   │   ├── robotic_arm.py            # Robotic arm simulation
│   │   └── environment.py            # Simulation environment
│   ├── controllers/
│   │   ├── pid_controller.py         # Traditional PID controller
│   │   └── nn_controller.py          # Neural network controller
│   ├── models/
│   │   └── neural_network.py         # NN architectures
│   └── training/
│       ├── trainer.py                # Training loop
│       └── dataset.py                # Dataset generation
├── experiments/
│   ├── train_nn.py                   # Train NN controller
│   ├── evaluate.py                   # Evaluation script
│   └── compare.py                    # Compare controllers
├── analysis/
│   └── visualize.py                  # Visualization tools
└── docs/
    ├── theory.md                     # Neural network theory
    └── results.md                    # Experimental results
```

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

### 1. Train the Neural Network Controller
```bash
python experiments/train_nn.py
```

### 2. Evaluate Controllers
```bash
python experiments/evaluate.py
```

### 3. Compare Performance
```bash
python experiments/compare.py
```

## Key Features

- **Realistic Robotic Arm Simulation**: 2-DOF arm with physics-based dynamics
- **Traditional PID Control**: Baseline controller with tuned parameters
- **Neural Network Control**: Deep learning-based adaptive controller
- **Comprehensive Analysis**: Performance metrics, visualization, and comparison
- **Extensible Design**: Easy to add new controllers or modify the arm dynamics

## Theory

### Neural Networks in Control Systems
Neural networks can learn complex, non-linear control policies through:
- **Supervised Learning**: Learning from expert demonstrations
- **Reinforcement Learning**: Learning through trial and error
- **Model-Based Learning**: Learning the system dynamics

### Robotic Arm Dynamics
The 2-DOF robotic arm follows standard manipulator dynamics:
- Joint angles: θ₁, θ₂
- Joint velocities: θ̇₁, θ̇₂
- Torques: τ₁, τ₂
- End-effector position: (x, y)

## Results

See `docs/results.md` for detailed experimental results and analysis.

## License
MIT License


