"""
Comparison script for PID vs Neural Network controllers.
Creates comprehensive comparison plots and analysis.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
from typing import Dict


def load_results(results_path: str) -> Dict:
    """Load evaluation results."""
    with open(results_path, 'rb') as f:
        results = pickle.load(f)
    return results


def plot_comparison_metrics(pid_results: Dict, nn_results: Dict, save_dir: str):
    """Create comparison plots for key metrics."""
    
    # Prepare data
    metrics = ['success_rate', 'avg_final_distance', 'avg_control_effort', 'avg_settling_time']
    metric_labels = ['Success Rate (%)', 'Avg Final Distance (m)', 
                     'Avg Control Effort', 'Avg Settling Time (steps)']
    
    pid_values = [pid_results['summary'][m] for m in metrics]
    nn_values = [nn_results['summary'][m] for m in metrics]
    
    # Create subplots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    for i, (metric, label) in enumerate(zip(metrics, metric_labels)):
        ax = axes[i]
        
        controllers = ['PID', 'Neural Network']
        values = [pid_values[i], nn_values[i]]
        colors = ['#3498db', '#e74c3c']
        
        bars = ax.bar(controllers, values, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
        
        # Add value labels on bars
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{value:.2f}',
                   ha='center', va='bottom', fontweight='bold')
        
        ax.set_ylabel(label, fontsize=11)
        ax.set_title(f'{label} Comparison', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'comparison_metrics.png'), dpi=150, bbox_inches='tight')
    print(f"Comparison metrics plot saved to {save_dir}/comparison_metrics.png")
    plt.show()


def plot_distribution_comparison(pid_results: Dict, nn_results: Dict, save_dir: str):
    """Plot distributions of performance metrics."""
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Final distance distribution
    axes[0, 0].hist(pid_results['final_distance'], bins=20, alpha=0.6, label='PID', color='#3498db')
    axes[0, 0].hist(nn_results['final_distance'], bins=20, alpha=0.6, label='NN', color='#e74c3c')
    axes[0, 0].set_xlabel('Final Distance (m)')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].set_title('Final Distance Distribution')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Control effort distribution
    axes[0, 1].hist(pid_results['control_effort'], bins=20, alpha=0.6, label='PID', color='#3498db')
    axes[0, 1].hist(nn_results['control_effort'], bins=20, alpha=0.6, label='NN', color='#e74c3c')
    axes[0, 1].set_xlabel('Control Effort')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].set_title('Control Effort Distribution')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Settling time distribution (only successful episodes)
    pid_settling = [t for t, s in zip(pid_results['settling_time'], pid_results['success']) if s]
    nn_settling = [t for t, s in zip(nn_results['settling_time'], nn_results['success']) if s]
    
    axes[1, 0].hist(pid_settling, bins=20, alpha=0.6, label='PID', color='#3498db')
    axes[1, 0].hist(nn_settling, bins=20, alpha=0.6, label='NN', color='#e74c3c')
    axes[1, 0].set_xlabel('Settling Time (steps)')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].set_title('Settling Time Distribution (Successful Episodes)')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Box plot comparison
    data = [pid_results['final_distance'], nn_results['final_distance']]
    bp = axes[1, 1].boxplot(data, labels=['PID', 'NN'], patch_artist=True)
    bp['boxes'][0].set_facecolor('#3498db')
    bp['boxes'][1].set_facecolor('#e74c3c')
    axes[1, 1].set_ylabel('Final Distance (m)')
    axes[1, 1].set_title('Final Distance Box Plot')
    axes[1, 1].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'distribution_comparison.png'), dpi=150, bbox_inches='tight')
    print(f"Distribution comparison plot saved to {save_dir}/distribution_comparison.png")
    plt.show()


def create_comparison_table(pid_results: Dict, nn_results: Dict, save_path: str):
    """Create a detailed comparison table."""
    
    table_data = []
    
    metrics = [
        ('Success Rate (%)', 'success_rate', '{:.2f}'),
        ('Avg Final Distance (m)', 'avg_final_distance', '{:.4f}'),
        ('Std Final Distance (m)', 'std_final_distance', '{:.4f}'),
        ('Avg Distance (m)', 'avg_distance', '{:.4f}'),
        ('Avg Control Effort', 'avg_control_effort', '{:.2f}'),
        ('Std Control Effort', 'std_control_effort', '{:.2f}'),
        ('Avg Settling Time (steps)', 'avg_settling_time', '{:.2f}')
    ]
    
    with open(save_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("CONTROLLER COMPARISON: PID vs Neural Network\n")
        f.write("=" * 80 + "\n\n")
        
        f.write(f"{'Metric':<35} {'PID':<20} {'Neural Network':<20}\n")
        f.write("-" * 80 + "\n")
        
        for metric_name, metric_key, fmt in metrics:
            pid_val = pid_results['summary'][metric_key]
            nn_val = nn_results['summary'][metric_key]
            
            pid_str = fmt.format(pid_val)
            nn_str = fmt.format(nn_val)
            
            f.write(f"{metric_name:<35} {pid_str:<20} {nn_str:<20}\n")
        
        f.write("\n" + "=" * 80 + "\n")
        f.write("ANALYSIS\n")
        f.write("=" * 80 + "\n\n")
        
        # Success rate comparison
        pid_success = pid_results['summary']['success_rate']
        nn_success = nn_results['summary']['success_rate']
        f.write(f"1. Success Rate:\n")
        if nn_success > pid_success:
            diff = nn_success - pid_success
            f.write(f"   Neural Network achieves {diff:.2f}% higher success rate\n\n")
        elif pid_success > nn_success:
            diff = pid_success - nn_success
            f.write(f"   PID achieves {diff:.2f}% higher success rate\n\n")
        else:
            f.write(f"   Both controllers achieve similar success rates\n\n")
        
        # Control effort comparison
        pid_effort = pid_results['summary']['avg_control_effort']
        nn_effort = nn_results['summary']['avg_control_effort']
        f.write(f"2. Control Effort:\n")
        if nn_effort < pid_effort:
            ratio = (1 - nn_effort/pid_effort) * 100
            f.write(f"   Neural Network uses {ratio:.1f}% less control effort\n\n")
        else:
            ratio = (nn_effort/pid_effort - 1) * 100
            f.write(f"   PID uses {ratio:.1f}% less control effort\n\n")
        
        # Settling time comparison
        pid_settling = pid_results['summary']['avg_settling_time']
        nn_settling = nn_results['summary']['avg_settling_time']
        f.write(f"3. Settling Time:\n")
        if nn_settling < pid_settling:
            diff = pid_settling - nn_settling
            f.write(f"   Neural Network settles {diff:.1f} steps faster\n\n")
        else:
            diff = nn_settling - pid_settling
            f.write(f"   PID settles {diff:.1f} steps faster\n\n")
    
    print(f"Comparison table saved to {save_path}")


def main():
    print("=" * 60)
    print("Controller Comparison Analysis")
    print("=" * 60)
    
    results_dir = 'results'
    results_path = os.path.join(results_dir, 'evaluation_results.pkl')
    
    # Check if results exist
    if not os.path.exists(results_path):
        print(f"\nError: Results file not found at {results_path}")
        print("Please run evaluate.py first to generate evaluation results.")
        return
    
    # Load results
    print("\nLoading evaluation results...")
    all_results = load_results(results_path)
    pid_results = all_results['pid']
    nn_results = all_results['nn']
    
    print("Results loaded successfully!")
    
    # Print summary
    print("\n" + "=" * 60)
    print("PID Controller Summary")
    print("=" * 60)
    for key, value in pid_results['summary'].items():
        print(f"  {key}: {value:.4f}")
    
    print("\n" + "=" * 60)
    print("Neural Network Controller Summary")
    print("=" * 60)
    for key, value in nn_results['summary'].items():
        print(f"  {key}: {value:.4f}")
    
    # Create comparison plots
    print("\n" + "=" * 60)
    print("Generating Comparison Plots")
    print("=" * 60)
    
    plot_comparison_metrics(pid_results, nn_results, results_dir)
    plot_distribution_comparison(pid_results, nn_results, results_dir)
    
    # Create comparison table
    table_path = os.path.join(results_dir, 'comparison_table.txt')
    create_comparison_table(pid_results, nn_results, table_path)
    
    print("\n" + "=" * 60)
    print("Comparison Complete!")
    print("=" * 60)
    print(f"\nAll results saved to: {results_dir}/")
    print("  - comparison_metrics.png")
    print("  - distribution_comparison.png")
    print("  - comparison_table.txt")


if __name__ == '__main__':
    main()

