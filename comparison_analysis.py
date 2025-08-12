"""
Generate detailed comparison tables and charts for gradient descent types
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# Set style
plt.style.use('default')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (15, 10)
plt.rcParams['font.size'] = 12

# Create detailed comparison data
comparison_data = {
    'Aspect': [
        'Data Usage',
        'Computational Cost',
        'Memory Usage',
        'Convergence Speed',
        'Convergence Stability',
        'Noise Level',
        'Best Use Case',
        'Learning Rate Sensitivity',
        'Scalability',
        'Parallelization',
        'Online Learning',
        'Precision'
    ],
    'Batch GD': [
        'Entire dataset',
        'High',
        'High',
        'Slow',
        'Very Stable',
        'Low',
        'Small datasets, precise convergence',
        'Low',
        'Poor',
        'Good',
        'No',
        'High'
    ],
    'Stochastic GD': [
        'Single example',
        'Low',
        'Low',
        'Fast',
        'Unstable',
        'High',
        'Large datasets, online learning',
        'High',
        'Excellent',
        'Poor',
        'Yes',
        'Low'
    ],
    'Mini-Batch GD': [
        'Subset of data',
        'Medium',
        'Medium',
        'Medium',
        'Moderate',
        'Medium',
        'Most practical applications',
        'Medium',
        'Good',
        'Medium',
        'Partial',
        'Medium-High'
    ]
}

# Create DataFrame
df_comparison = pd.DataFrame(comparison_data)

print("=" * 100)
print("COMPREHENSIVE COMPARISON OF GRADIENT DESCENT TYPES")
print("=" * 100)
print("\nDetailed Comparison Table:")
print("-" * 100)
print(df_comparison.to_string(index=False))

# Save comparison table
df_comparison.to_csv('gradient_descent_detailed_comparison.csv', index=False)
print("\nDetailed comparison table saved to 'gradient_descent_detailed_comparison.csv'")

# Create visual comparison charts
fig, axes = plt.subplots(2, 3, figsize=(20, 12))

# 1. Radar Chart
ax1 = plt.subplot(2, 3, 1, projection='polar')

categories = ['Speed', 'Stability', 'Memory Efficiency', 'Accuracy', 'Scalability', 'Parallelization']
batch_scores = [2, 5, 2, 5, 2, 4]  # Slow, very stable, high memory, accurate, poor scaling, good parallelization
sgd_scores = [5, 2, 5, 3, 5, 2]    # Fast, unstable, low memory, less accurate, good scaling, poor parallelization
mb_scores = [4, 4, 4, 4, 4, 3]     # Balanced scores

angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
angles += angles[:1]

batch_scores += batch_scores[:1]
sgd_scores += sgd_scores[:1]
mb_scores += mb_scores[:1]

ax1.plot(angles, batch_scores, 'o-', linewidth=2, label='Batch GD', color='red')
ax1.fill(angles, batch_scores, alpha=0.25, color='red')
ax1.plot(angles, sgd_scores, 'o-', linewidth=2, label='Stochastic GD', color='blue')
ax1.fill(angles, sgd_scores, alpha=0.25, color='blue')
ax1.plot(angles, mb_scores, 'o-', linewidth=2, label='Mini-Batch GD', color='green')
ax1.fill(angles, mb_scores, alpha=0.25, color='green')

ax1.set_xticks(angles[:-1])
ax1.set_xticklabels(categories)
ax1.set_ylim(0, 5)
ax1.set_yticks([1, 2, 3, 4, 5])
ax1.set_yticklabels(['1', '2', '3', '4', '5'])
ax1.set_title('Performance Comparison (1-5 Scale)', size=12, pad=20)
ax1.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))

# 2. Bar Chart - Computational Characteristics
ax2 = plt.subplot(2, 3, 2)
aspects = ['Speed', 'Memory Usage', 'Stability']
batch_values = [2, 1, 5]  # Slow, high memory, very stable
sgd_values = [5, 5, 1]    # Fast, low memory, unstable
mb_values = [4, 3, 3]     # Medium for all

x = np.arange(len(aspects))
width = 0.25

ax2.bar(x - width, batch_values, width, label='Batch GD', color='red', alpha=0.7)
ax2.bar(x, sgd_values, width, label='Stochastic GD', color='blue', alpha=0.7)
ax2.bar(x + width, mb_values, width, label='Mini-Batch GD', color='green', alpha=0.7)

ax2.set_xlabel('Characteristics')
ax2.set_ylabel('Score (1-5)')
ax2.set_title('Computational Characteristics')
ax2.set_xticks(x)
ax2.set_xticklabels(aspects)
ax2.legend()
ax2.set_ylim(0, 5)

# 3. Heatmap - Simplified version
ax3 = plt.subplot(2, 3, 3)
# Create a simplified numerical comparison for heatmap
aspects_simple = ['Speed', 'Stability', 'Memory', 'Accuracy', 'Scalability']
batch_scores_simple = [2, 5, 1, 5, 2]
sgd_scores_simple = [5, 1, 5, 3, 5]
mb_scores_simple = [4, 3, 3, 4, 4]

heatmap_data_simple = pd.DataFrame({
    'Batch GD': batch_scores_simple,
    'Stochastic GD': sgd_scores_simple,
    'Mini-Batch GD': mb_scores_simple
}, index=aspects_simple)

sns.heatmap(heatmap_data_simple, annot=True, fmt='d', cmap='RdYlGn', ax=ax3)
ax3.set_title('Gradient Descent Types Comparison')

# 4. Pie Chart - Use Cases
ax4 = plt.subplot(2, 3, 4)
use_cases = ['Small Datasets', 'Large Datasets', 'Online Learning', 'General Purpose']
batch_usage = [80, 5, 0, 15]
sgd_usage = [5, 70, 20, 5]
mb_usage = [15, 25, 10, 50]

ax4.pie(batch_usage, labels=use_cases, autopct='%1.1f%%', startangle=90)
ax4.set_title('Batch GD Use Cases')

# 5. Pie Chart - Stochastic GD Use Cases
ax5 = plt.subplot(2, 3, 5)
ax5.pie(sgd_usage, labels=use_cases, autopct='%1.1f%%', startangle=90)
ax5.set_title('Stochastic GD Use Cases')

# 6. Pie Chart - Mini-Batch GD Use Cases
ax6 = plt.subplot(2, 3, 6)
ax6.pie(mb_usage, labels=use_cases, autopct='%1.1f%%', startangle=90)
ax6.set_title('Mini-Batch GD Use Cases')

plt.tight_layout()
plt.savefig('gradient_descent_comprehensive_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

# Create summary table
summary_data = {
    'Type': ['Batch GD', 'Stochastic GD', 'Mini-Batch GD'],
    'Best For': [
        'Small datasets, precise convergence needed',
        'Large datasets, online learning, limited memory',
        'Most practical applications, balanced approach'
    ],
    'Avoid When': [
        'Large datasets, limited memory, need for speed',
        'Stability is crucial, small datasets',
        'Extreme precision or speed is required'
    ],
    'Typical Learning Rate': ['0.01-0.1', '0.001-0.01', '0.01-0.1'],
    'Convergence': ['Guaranteed for convex functions', 'May oscillate', 'Generally stable'],
    'Memory Complexity': ['O(n)', 'O(1)', 'O(batch_size)']
}

df_summary = pd.DataFrame(summary_data)
print("\n" + "=" * 100)
print("SUMMARY TABLE")
print("=" * 100)
print(df_summary.to_string(index=False))

# Save summary table
df_summary.to_csv('gradient_descent_summary.csv', index=False)
print("\nSummary table saved to 'gradient_descent_summary.csv'")

# Create decision tree visualization
print("\n" + "=" * 100)
print("DECISION TREE FOR CHOOSING GRADIENT DESCENT TYPE")
print("=" * 100)
print("""
Dataset Size?
├── Small (< 10K samples)
│   └── Need high precision?
│       ├── Yes → Batch GD
│       └── No → Mini-Batch GD
├── Medium (10K - 1M samples)
│   └── Mini-Batch GD
└── Large (> 1M samples)
    ├── Online learning needed?
    │   ├── Yes → Stochastic GD
    │   └── No → Mini-Batch GD
    └── Memory constrained?
        ├── Yes → Stochastic GD
        └── No → Mini-Batch GD

Additional Considerations:
- If parallelization is important → Batch GD
- If real-time updates needed → Stochastic GD
- If unsure → Start with Mini-Batch GD
""")

print("\nAll comparison files generated successfully!")
print("Files created:")
print("- gradient_descent_detailed_comparison.csv")
print("- gradient_descent_summary.csv") 
print("- gradient_descent_comprehensive_comparison.png")
