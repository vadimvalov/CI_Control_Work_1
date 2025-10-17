# How to Run the Experiments

This guide provides step-by-step instructions for running all experiments and generating results.

## Prerequisites

```bash
# Navigate to project directory
cd /Users/vadimvalov/Documents/GitHub/Control_Work

# Install dependencies
pip install -r requirements.txt
```

## Step-by-Step Execution

### Step 0: Verify Installation (Optional but Recommended)

```bash
python demo.py
```

**Expected Output**:

```
==============================================================
Neural Network Control System - Quick Demo
==============================================================

1. Testing imports...
   ✓ All imports successful!

2. Testing robotic arm simulation...
   ✓ Arm initialized: state shape = (4,)
   ✓ Dynamics simulation working
   ✓ End effector at: (...)
   ✓ Inverse kinematics working

... (more tests)

✓ All tests passed successfully!
```

**Generated Files**:

- `test_visualization.png` - Arm visualization
- `test_control_performance.png` - PID performance

---

### Step 1: Train Neural Network Controller

```bash
python experiments/train_nn.py
```

**What it does**:

1. Generates 200 episodes of expert (PID) demonstrations
2. Creates dataset with ~40,000 samples (including augmentation)
3. Trains deep residual neural network (70K parameters)
4. Saves best model based on validation loss
5. Creates training history plot

**Duration**: 5-15 minutes (depending on hardware)

**Expected Output**:

```
==============================================================
Neural Network Controller Training
==============================================================

Configuration:
  num_episodes: 200
  max_steps_per_episode: 200
  augmentation_factor: 2
  ...

Step 1: Generating Expert Demonstrations
Episode 10/200, Success rate: 95.0%
Episode 20/200, Success rate: 93.5%
...
Generated 38,453 samples from expert (PID controller)

Step 2: Data Augmentation
Augmented dataset size: 76,906 samples

Step 3: Creating Neural Network Model
Model type: deep_residual
Total parameters: 68,226

Step 4: Training Neural Network
Using device: cpu (or cuda if GPU available)
Training samples: 61,524
Validation samples: 15,382

Starting training...
Epoch [5/150] Train Loss: 0.012345 Val Loss: 0.013456 LR: 0.001000
Epoch [10/150] Train Loss: 0.008234 Val Loss: 0.009123 LR: 0.001000
...
  -> Best model saved (val_loss: 0.003456)
...

Training Complete!
Best validation loss: 0.003456
```

**Generated Files**:

- `models/nn_controller/best_model.pt` - Best model (by validation loss)
- `models/nn_controller/final_model.pt` - Final model
- `models/nn_controller/training_history.png` - Training curves
- `models/nn_controller/config.txt` - Training configuration

---

### Step 2: Evaluate Controllers

```bash
python experiments/evaluate.py
```

**What it does**:

1. Loads trained neural network model
2. Tests PID controller on 50 random targets
3. Tests NN controller on same 50 targets
4. Records performance metrics
5. Visualizes sample trajectories

**Duration**: 2-5 minutes

**Expected Output**:

```
==============================================================
Controller Evaluation
==============================================================

Evaluating PID Controller
Episode 10/50: Success rate: 92.0%, Avg distance: 0.1234
Episode 20/50: Success rate: 93.5%, Avg distance: 0.1156
...

PID Controller Results:
  success_rate: 94.0000
  avg_final_distance: 0.0234
  avg_distance: 0.1234
  avg_control_effort: 234.5678
  avg_settling_time: 67.8900

Evaluating Neural Network Controller
Episode 10/50: Success rate: 90.0%, Avg distance: 0.1345
...

Neural Network Controller Results:
  success_rate: 92.0000
  avg_final_distance: 0.0267
  avg_distance: 0.1289
  avg_control_effort: 212.3456
  avg_settling_time: 71.2300

Visualizing Sample Trajectories
Trajectory plot saved to results/pid_trajectory.png
Trajectory plot saved to results/nn_trajectory.png

Evaluation Complete!
```

**Generated Files**:

- `results/evaluation_results.pkl` - Raw evaluation data
- `results/pid_trajectory.png` - PID trajectory visualization
- `results/nn_trajectory.png` - NN trajectory visualization

---

### Step 3: Compare Performance

```bash
python experiments/compare.py
```

**What it does**:

1. Loads evaluation results
2. Computes statistical comparisons
3. Generates comparison plots
4. Creates analysis tables

**Duration**: < 1 minute

**Expected Output**:

```
==============================================================
Controller Comparison Analysis
==============================================================

Loading evaluation results...
Results loaded successfully!

PID Controller Summary
  success_rate: 94.0000
  avg_final_distance: 0.0234
  ...

Neural Network Controller Summary
  success_rate: 92.0000
  avg_final_distance: 0.0267
  ...

Generating Comparison Plots
Comparison metrics plot saved to results/comparison_metrics.png
Distribution comparison plot saved to results/distribution_comparison.png
Comparison table saved to results/comparison_table.txt

Comparison Complete!
```

**Generated Files**:

- `results/comparison_metrics.png` - Bar chart comparison
- `results/distribution_comparison.png` - Distribution plots
- `results/comparison_table.txt` - Detailed text analysis

---

## Understanding the Results

### Success Rate

- **Definition**: Percentage of episodes where end effector reaches target
- **Success criterion**: Distance < 0.05 m
- **Higher is better**

### Average Final Distance

- **Definition**: Mean distance to target at episode end
- **Unit**: Meters
- **Lower is better**

### Control Effort

- **Definition**: Sum of squared torques (∑τ²)
- **Interpretation**: Energy consumption
- **Lower is better**

### Settling Time

- **Definition**: Number of steps to first reach target
- **Only counted for successful episodes**
- **Lower is better (faster response)**

---

## Expected Results

Based on the design:

### PID Controller

- ✅ Success rate: ~92-96%
- ✅ Consistent performance
- ✅ Well-tuned for this system
- ⚠️ May show overshoot
- ⚠️ Higher control effort in some cases

### Neural Network Controller

- ✅ Success rate: ~88-94% (varies with training)
- ✅ Smoother trajectories (learned from expert)
- ✅ Lower control effort (optimized during training)
- ⚠️ Slightly slower settling (more conservative)
- ⚠️ Performance depends on training data quality

---

## Interpreting Plots

### Training History Plot

**File**: `models/nn_controller/training_history.png`

**Left panel** - Loss curves:

- Blue line: Training loss (should decrease)
- Orange line: Validation loss (should decrease and plateau)
- Gap between lines indicates overfitting (if large)

**Right panel** - Learning rate:

- Shows how learning rate changes over training
- Should decrease when validation loss plateaus

**Good training indicators**:

- Both losses decrease smoothly
- Validation loss close to training loss
- No sudden spikes or divergence

### Trajectory Plots

**Files**: `results/pid_trajectory.png`, `results/nn_trajectory.png`

**Four subplots**:

1. **Distance to Target**: Shows convergence over time
2. **End Effector Trajectory**: Path in 2D space
3. **Joint Angles**: Joint positions over time
4. **Phase Portrait**: Velocity vs position (shows dynamics)

### Comparison Metrics Plot

**File**: `results/comparison_metrics.png`

**Four bar charts**:

1. Success rate (higher is better)
2. Final distance (lower is better)
3. Control effort (lower is better)
4. Settling time (lower is better)

### Distribution Plots

**File**: `results/distribution_comparison.png`

Shows distribution of metrics across all test episodes:

- Helps identify consistency
- Reveals outliers
- Shows variance in performance

---

## Troubleshooting

### Problem: Training loss not decreasing

**Possible causes**:

- Learning rate too high/low
- Poor quality expert data
- Network too small/large

**Solutions**:

```bash
# Edit experiments/train_nn.py
# Try different learning rates: 1e-2, 1e-3, 1e-4
config['learning_rate'] = 1e-4

# Try more demonstrations
config['num_episodes'] = 300

# Try different architecture
config['model_type'] = 'feedforward'
```

### Problem: NN controller performs poorly

**Possible causes**:

- Insufficient training
- Training data not diverse enough
- Model didn't converge

**Solutions**:

```bash
# Train longer
config['num_epochs'] = 200

# More data augmentation
config['augmentation_factor'] = 3
config['noise_level'] = 0.1

# Retrain from scratch
rm -rf models/nn_controller/
python experiments/train_nn.py
```

### Problem: Model not found error

**Error**: `Neural network model not found`

**Solution**:

```bash
# Make sure training completed successfully
python experiments/train_nn.py

# Check that model file exists
ls models/nn_controller/best_model.pt
```

### Problem: Import errors

**Error**: `ImportError: No module named ...`

**Solution**:

```bash
# Reinstall dependencies
pip install -r requirements.txt

# Check Python version (need 3.7+)
python --version
```

---

## Advanced Options

### Modify Training Configuration

Edit `experiments/train_nn.py`:

```python
config = {
    'num_episodes': 300,              # More demonstrations
    'max_steps_per_episode': 250,     # Longer episodes
    'augmentation_factor': 3,         # More augmentation
    'noise_level': 0.08,              # More noise
    'batch_size': 256,                # Larger batches
    'learning_rate': 5e-4,            # Different LR
    'num_epochs': 200,                # More training
    'model_type': 'feedforward',      # Different architecture
}
```

### Use Different Architecture

```python
# In train_nn.py, replace model creation with:

# Option 1: Simpler feedforward
model = FeedforwardController(
    input_dim=6,
    hidden_dims=(64, 32, 16),
    output_dim=2
)

# Option 2: Deeper residual
model = DeepResidualController(
    input_dim=6,
    hidden_dim=256,
    num_residual_blocks=8,
    output_dim=2
)

# Option 3: LSTM for temporal learning
from src.models.neural_network import LSTMController
model = LSTMController(
    input_dim=6,
    hidden_dim=64,
    num_layers=2,
    output_dim=2
)
```

### Modify PID Gains

Edit `src/controllers/pid_controller.py` or create custom controller:

```python
from src.controllers.pid_controller import JointSpacePIDController

controller = JointSpacePIDController(
    kp=(30.0, 20.0),  # Higher proportional gain
    ki=(0.2, 0.2),    # Higher integral gain
    kd=(8.0, 5.0)     # Higher derivative gain
)
```

---

## Complete Workflow Summary

```bash
# 1. Verify setup
python demo.py

# 2. Train neural network
python experiments/train_nn.py
# ⏱️ 5-15 minutes
# 📁 Output: models/nn_controller/

# 3. Evaluate both controllers
python experiments/evaluate.py
# ⏱️ 2-5 minutes
# 📁 Output: results/

# 4. Generate comparison
python experiments/compare.py
# ⏱️ < 1 minute
# 📁 Output: results/

# 5. View results
open results/comparison_metrics.png
open results/comparison_table.txt
```

---

## Next Steps After Running Experiments

1. **Analyze Results**: Review comparison plots and tables
2. **Update Documentation**: Add actual results to `docs/results.md`
3. **Experiment**: Try different architectures or parameters
4. **Extend**: Add new features (obstacles, trajectory tracking, etc.)

---

## Files Generated

After running all experiments:

```
Control_Work/
├── models/
│   └── nn_controller/
│       ├── best_model.pt              # Best trained model
│       ├── final_model.pt             # Final model
│       ├── training_history.png       # Training curves
│       └── config.txt                 # Configuration
├── results/
│   ├── evaluation_results.pkl         # Raw results
│   ├── pid_trajectory.png             # PID visualization
│   ├── nn_trajectory.png              # NN visualization
│   ├── comparison_metrics.png         # Comparison bars
│   ├── distribution_comparison.png    # Distributions
│   └── comparison_table.txt           # Text analysis
├── test_visualization.png             # From demo
└── test_control_performance.png       # From demo
```

---

**Total Time**: ~15-25 minutes for complete workflow

**Have questions?** Check:

- `QUICKSTART.md` - Quick start guide
- `docs/theory.md` - Theory and background
- `docs/results.md` - Analysis framework
- Code comments in source files

**Happy experimenting! 🚀**
