"""
Quick demonstration script to test the project setup.
Run this to verify everything is working correctly.
"""

import sys
import numpy as np
import matplotlib.pyplot as plt

print("=" * 60)
print("Neural Network Control System - Quick Demo")
print("=" * 60)

# Test imports
print("\n1. Testing imports...")
try:
    from src.simulation.robotic_arm import RoboticArm2DOF
    from src.simulation.environment import ArmControlEnvironment
    from src.controllers.pid_controller import JointSpacePIDController
    from src.models.neural_network import FeedforwardController
    print("   ✓ All imports successful!")
except ImportError as e:
    print(f"   ✗ Import error: {e}")
    print("   Please run: pip install -r requirements.txt")
    sys.exit(1)

# Test robotic arm simulation
print("\n2. Testing robotic arm simulation...")
try:
    arm = RoboticArm2DOF()
    state = arm.reset()
    print(f"   ✓ Arm initialized: state shape = {state.shape}")
    
    # Test dynamics
    torques = np.array([1.0, 0.5])
    new_state, reward, done = arm.step(torques)
    print(f"   ✓ Dynamics simulation working")
    
    # Test kinematics
    x, y = arm.get_end_effector_position()
    print(f"   ✓ End effector at: ({x:.3f}, {y:.3f})")
    
    # Test inverse kinematics
    ik_result = arm.inverse_kinematics(1.5, 0.5)
    if ik_result:
        print(f"   ✓ Inverse kinematics working")
except Exception as e:
    print(f"   ✗ Error: {e}")
    sys.exit(1)

# Test environment
print("\n3. Testing control environment...")
try:
    env = ArmControlEnvironment()
    obs = env.reset(target=np.array([1.5, 0.5]))
    print(f"   ✓ Environment initialized")
    print(f"   ✓ Target: {obs['target_pos']}")
    print(f"   ✓ Distance: {obs['distance_to_target']:.3f} m")
except Exception as e:
    print(f"   ✗ Error: {e}")
    sys.exit(1)

# Test PID controller
print("\n4. Testing PID controller...")
try:
    controller = JointSpacePIDController()
    controller.reset()
    
    # Run a few control steps
    target = np.array([1.5, 0.5])
    obs = env.reset(target=target)
    
    for step in range(20):
        state = obs['state']
        ik_result = arm.inverse_kinematics(target[0], target[1])
        
        if ik_result:
            target_angles = np.array(ik_result)
            torques = controller.compute(target_angles, state[:2], env.dt)
            obs, _, done, info = env.step(torques)
    
    print(f"   ✓ PID controller working")
    print(f"   ✓ Final distance: {obs['distance_to_target']:.4f} m")
except Exception as e:
    print(f"   ✗ Error: {e}")
    sys.exit(1)

# Test neural network model
print("\n5. Testing neural network model...")
try:
    model = FeedforwardController(
        input_dim=6,
        hidden_dims=(64, 32),
        output_dim=2
    )
    
    # Test forward pass
    test_input = np.random.randn(6)
    output = model.predict(test_input[:4], test_input[4:])
    
    print(f"   ✓ Neural network initialized")
    print(f"   ✓ Forward pass successful: output shape = {output.shape}")
    
    # Count parameters
    num_params = sum(p.numel() for p in model.parameters())
    print(f"   ✓ Total parameters: {num_params:,}")
except Exception as e:
    print(f"   ✗ Error: {e}")
    sys.exit(1)

# Test visualization
print("\n6. Testing visualization...")
try:
    fig, ax = plt.subplots(figsize=(6, 6))
    env.render(ax)
    ax.set_title("Robotic Arm Test Visualization")
    plt.savefig('test_visualization.png', dpi=100, bbox_inches='tight')
    plt.close()
    print(f"   ✓ Visualization successful")
    print(f"   ✓ Saved to: test_visualization.png")
except Exception as e:
    print(f"   ✗ Error: {e}")
    print(f"   (Non-critical, might need display)")

# Run a complete episode
print("\n7. Running complete control episode...")
try:
    env = ArmControlEnvironment(max_steps=100)
    controller = JointSpacePIDController()
    
    target = np.array([1.2, 0.8])
    obs = env.reset(target=target)
    controller.reset()
    
    distances = []
    
    for step in range(100):
        state = obs['state']
        ik_result = env.arm.inverse_kinematics(target[0], target[1])
        
        if ik_result:
            target_angles = np.array(ik_result)
            torques = controller.compute(target_angles, state[:2], env.dt)
        else:
            torques = np.zeros(2)
        
        obs, reward, done, info = env.step(torques)
        distances.append(obs['distance_to_target'])
        
        if info['success']:
            print(f"   ✓ Target reached in {step} steps!")
            break
    
    if not info['success']:
        print(f"   ○ Episode completed, final distance: {distances[-1]:.4f} m")
    
    # Plot distance over time
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(distances, linewidth=2)
    ax.axhline(y=0.05, color='r', linestyle='--', label='Success threshold')
    ax.set_xlabel('Step')
    ax.set_ylabel('Distance to Target (m)')
    ax.set_title('PID Controller Performance')
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig('test_control_performance.png', dpi=100, bbox_inches='tight')
    plt.close()
    print(f"   ✓ Performance plot saved to: test_control_performance.png")
    
except Exception as e:
    print(f"   ✗ Error: {e}")
    sys.exit(1)

# Summary
print("\n" + "=" * 60)
print("Summary")
print("=" * 60)
print("✓ All tests passed successfully!")
print("\nYour project is ready to use. Next steps:")
print("1. Run: python experiments/train_nn.py  (to train neural network)")
print("2. Run: python experiments/evaluate.py  (to evaluate controllers)")
print("3. Run: python experiments/compare.py   (to compare performance)")
print("\nFor more information, see:")
print("- QUICKSTART.md - Quick start guide")
print("- docs/theory.md - Theory and fundamentals")
print("- docs/results.md - Experimental results")
print("\nGenerated test files:")
print("- test_visualization.png")
print("- test_control_performance.png")
print("\n" + "=" * 60)

