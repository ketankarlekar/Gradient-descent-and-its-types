"""
Gradient Descent: A Comprehensive Guide
======================================

This script provides a detailed exploration of gradient descent, including:
- Mathematical intuition and theory
- Three types of gradient descent (Batch, Stochastic, Mini-Batch)
- Python implementations with detailed comments
- Visualizations and animations
- Comparison tables and charts

Author: AI Assistant
Date: 2024
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.animation import FuncAnimation
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
import warnings
warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('default')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 12

print("=" * 80)
print("GRADIENT DESCENT: A COMPREHENSIVE GUIDE")
print("=" * 80)

# ============================================================================
# 1. MATHEMATICAL INTUITION AND THEORY
# ============================================================================

print("\n1. MATHEMATICAL INTUITION AND THEORY")
print("-" * 50)

print("""
What is Gradient Descent?
-------------------------
Gradient descent is an iterative optimization algorithm used to find the minimum 
of a function. It's particularly important in machine learning for minimizing 
cost functions.

Mathematical Foundation:
-----------------------
The core idea is to update parameters in the opposite direction of the gradient:

θ_new = θ_old - α * ∇J(θ)

Where:
- θ are the parameters we want to optimize
- α is the learning rate (step size)
- ∇J(θ) is the gradient of the cost function

Why Gradient Descent Works:
--------------------------
1. Gradient Direction: The gradient points in the direction of steepest ascent
2. Opposite Direction: We move in the opposite direction to find the minimum
3. Learning Rate: Controls how big steps we take
4. Convergence: Repeated updates eventually lead to the minimum
""")

# ============================================================================
# 2. TYPES OF GRADIENT DESCENT
# ============================================================================

print("\n2. TYPES OF GRADIENT DESCENT")
print("-" * 50)

print("""
Batch Gradient Descent:
- Uses the entire dataset to compute the gradient
- Most accurate but computationally expensive
- Guaranteed to converge to global minimum for convex functions

Stochastic Gradient Descent (SGD):
- Uses a single training example per iteration
- Faster but more noisy updates
- May not converge to exact minimum but gets close

Mini-Batch Gradient Descent:
- Uses a subset of the dataset (mini-batch)
- Balances accuracy and computational efficiency
- Most commonly used in practice
""")

# ============================================================================
# 3. SAMPLE COST FUNCTION FOR VISUALIZATION
# ============================================================================

print("\n3. SAMPLE COST FUNCTION FOR VISUALIZATION")
print("-" * 50)

# Define our sample cost function and its derivative
def cost_function(x):
    """Sample cost function: f(x) = x^2 + 2x + 1"""
    return x**2 + 2*x + 1

def gradient_function(x):
    """Derivative of the cost function: f'(x) = 2x + 2"""
    return 2*x + 2

# Plot the cost function
x = np.linspace(-5, 3, 100)
y = cost_function(x)

plt.figure(figsize=(10, 6))
plt.plot(x, y, 'b-', linewidth=2, label='Cost Function: f(x) = x² + 2x + 1')
plt.axvline(x=-1, color='r', linestyle='--', label='Global Minimum (x = -1)')
plt.xlabel('x')
plt.ylabel('f(x)')
plt.title('Sample Cost Function for Gradient Descent Visualization')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('cost_function.png', dpi=300, bbox_inches='tight')
plt.show()

print(f"Global minimum occurs at x = -1, f(-1) = {cost_function(-1):.2f}")

# ============================================================================
# 4. BATCH GRADIENT DESCENT IMPLEMENTATION
# ============================================================================

print("\n4. BATCH GRADIENT DESCENT IMPLEMENTATION")
print("-" * 50)

def batch_gradient_descent(cost_func, gradient_func, initial_x, learning_rate=0.1, 
                          max_iterations=100, tolerance=1e-6):
    """
    Batch Gradient Descent implementation
    
    Parameters:
    - cost_func: The cost function to minimize
    - gradient_func: The gradient function
    - initial_x: Starting point
    - learning_rate: Step size (α)
    - max_iterations: Maximum number of iterations
    - tolerance: Convergence tolerance
    
    Returns:
    - x_history: History of x values
    - cost_history: History of cost values
    """
    x = initial_x
    x_history = [x]
    cost_history = [cost_func(x)]
    
    print(f"Starting Batch GD at x = {x:.4f}")
    print(f"Learning rate: {learning_rate}")
    print(f"Target minimum: x = -1, f(-1) = {cost_func(-1):.4f}")
    print("\nIteration | x-value | Cost | Gradient")
    print("-" * 40)
    
    for i in range(max_iterations):
        # Compute gradient at current point
        gradient = gradient_func(x)
        
        # Update x using gradient descent rule
        x_new = x - learning_rate * gradient
        
        # Store history
        x_history.append(x_new)
        cost_history.append(cost_func(x_new))
        
        # Print progress
        if i % 10 == 0 or i < 5:
            print(f"{i:9d} | {x:7.4f} | {cost_func(x):6.4f} | {gradient:8.4f}")
        
        # Check convergence
        if abs(x_new - x) < tolerance:
            print(f"\nConverged after {i+1} iterations!")
            break
            
        x = x_new
    
    print(f"\nFinal result: x = {x:.6f}, f(x) = {cost_func(x):.6f}")
    return x_history, cost_history

# Run batch gradient descent
print("Running Batch Gradient Descent...")
x_history_batch, cost_history_batch = batch_gradient_descent(
    cost_function, gradient_function, initial_x=2.0, learning_rate=0.1
)

# ============================================================================
# 5. STOCHASTIC GRADIENT DESCENT IMPLEMENTATION
# ============================================================================

print("\n5. STOCHASTIC GRADIENT DESCENT IMPLEMENTATION")
print("-" * 50)

def stochastic_gradient_descent(cost_func, gradient_func, initial_x, learning_rate=0.1,
                               max_iterations=100, tolerance=1e-6):
    """
    Stochastic Gradient Descent implementation
    
    Note: For our simple 1D function, we'll simulate SGD by adding some noise
    to the gradient to represent the stochastic nature.
    """
    x = initial_x
    x_history = [x]
    cost_history = [cost_func(x)]
    
    print(f"Starting Stochastic GD at x = {x:.4f}")
    print(f"Learning rate: {learning_rate}")
    print("\nIteration | x-value | Cost | Gradient (with noise)")
    print("-" * 50)
    
    for i in range(max_iterations):
        # Compute gradient with added noise (simulating stochastic nature)
        true_gradient = gradient_func(x)
        noise = np.random.normal(0, 0.1)  # Small random noise
        stochastic_gradient = true_gradient + noise
        
        # Update x using stochastic gradient descent rule
        x_new = x - learning_rate * stochastic_gradient
        
        # Store history
        x_history.append(x_new)
        cost_history.append(cost_func(x_new))
        
        # Print progress
        if i % 10 == 0 or i < 5:
            print(f"{i:9d} | {x:7.4f} | {cost_func(x):6.4f} | {stochastic_gradient:8.4f}")
        
        # Check convergence
        if abs(x_new - x) < tolerance:
            print(f"\nConverged after {i+1} iterations!")
            break
            
        x = x_new
    
    print(f"\nFinal result: x = {x:.6f}, f(x) = {cost_func(x):.6f}")
    return x_history, cost_history

# Run stochastic gradient descent
print("Running Stochastic Gradient Descent...")
x_history_sgd, cost_history_sgd = stochastic_gradient_descent(
    cost_function, gradient_function, initial_x=2.0, learning_rate=0.1
)

# ============================================================================
# 6. MINI-BATCH GRADIENT DESCENT IMPLEMENTATION
# ============================================================================

print("\n6. MINI-BATCH GRADIENT DESCENT IMPLEMENTATION")
print("-" * 50)

def mini_batch_gradient_descent(cost_func, gradient_func, initial_x, learning_rate=0.1,
                               max_iterations=100, tolerance=1e-6, batch_size=5):
    """
    Mini-Batch Gradient Descent implementation
    
    Note: For our simple 1D function, we'll simulate mini-batch by averaging
    multiple noisy gradients.
    """
    x = initial_x
    x_history = [x]
    cost_history = [cost_func(x)]
    
    print(f"Starting Mini-Batch GD at x = {x:.4f}")
    print(f"Learning rate: {learning_rate}")
    print(f"Batch size: {batch_size}")
    print("\nIteration | x-value | Cost | Avg Gradient")
    print("-" * 40)
    
    for i in range(max_iterations):
        # Compute mini-batch gradient (average of multiple noisy gradients)
        true_gradient = gradient_func(x)
        mini_batch_gradients = []
        
        for _ in range(batch_size):
            noise = np.random.normal(0, 0.05)  # Smaller noise than SGD
            mini_batch_gradients.append(true_gradient + noise)
        
        avg_gradient = np.mean(mini_batch_gradients)
        
        # Update x using mini-batch gradient descent rule
        x_new = x - learning_rate * avg_gradient
        
        # Store history
        x_history.append(x_new)
        cost_history.append(cost_func(x_new))
        
        # Print progress
        if i % 10 == 0 or i < 5:
            print(f"{i:9d} | {x:7.4f} | {cost_func(x):6.4f} | {avg_gradient:8.4f}")
        
        # Check convergence
        if abs(x_new - x) < tolerance:
            print(f"\nConverged after {i+1} iterations!")
            break
            
        x = x_new
    
    print(f"\nFinal result: x = {x:.6f}, f(x) = {cost_func(x):.6f}")
    return x_history, cost_history

# Run mini-batch gradient descent
print("Running Mini-Batch Gradient Descent...")
x_history_mb, cost_history_mb = mini_batch_gradient_descent(
    cost_function, gradient_function, initial_x=2.0, learning_rate=0.1, batch_size=5
)

# ============================================================================
# 7. VISUALIZATION OF GRADIENT DESCENT PROCESS
# ============================================================================

print("\n7. VISUALIZATION OF GRADIENT DESCENT PROCESS")
print("-" * 50)

# Create visualization showing the path of gradient descent
plt.figure(figsize=(15, 10))

# Plot the cost function
x_plot = np.linspace(-5, 3, 100)
y_plot = cost_function(x_plot)

plt.subplot(2, 2, 1)
plt.plot(x_plot, y_plot, 'b-', linewidth=2, label='Cost Function')
plt.plot(x_history_batch, cost_history_batch, 'ro-', markersize=4, label='Batch GD Path')
plt.axvline(x=-1, color='g', linestyle='--', label='Global Minimum')
plt.xlabel('x')
plt.ylabel('f(x)')
plt.title('Batch Gradient Descent')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(2, 2, 2)
plt.plot(x_plot, y_plot, 'b-', linewidth=2, label='Cost Function')
plt.plot(x_history_sgd, cost_history_sgd, 'mo-', markersize=4, label='Stochastic GD Path')
plt.axvline(x=-1, color='g', linestyle='--', label='Global Minimum')
plt.xlabel('x')
plt.ylabel('f(x)')
plt.title('Stochastic Gradient Descent')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(2, 2, 3)
plt.plot(x_plot, y_plot, 'b-', linewidth=2, label='Cost Function')
plt.plot(x_history_mb, cost_history_mb, 'co-', markersize=4, label='Mini-Batch GD Path')
plt.axvline(x=-1, color='g', linestyle='--', label='Global Minimum')
plt.xlabel('x')
plt.ylabel('f(x)')
plt.title('Mini-Batch Gradient Descent')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot convergence comparison
plt.subplot(2, 2, 4)
iterations = range(len(cost_history_batch))
plt.plot(iterations, cost_history_batch, 'r-', linewidth=2, label='Batch GD')
plt.plot(range(len(cost_history_sgd)), cost_history_sgd, 'm-', linewidth=2, label='Stochastic GD')
plt.plot(range(len(cost_history_mb)), cost_history_mb, 'c-', linewidth=2, label='Mini-Batch GD')
plt.axhline(y=cost_function(-1), color='g', linestyle='--', label='Optimal Cost')
plt.xlabel('Iteration')
plt.ylabel('Cost')
plt.title('Convergence Comparison')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('gradient_descent_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

# ============================================================================
# 8. ANIMATED GRADIENT DESCENT
# ============================================================================

print("\n8. CREATING ANIMATED GRADIENT DESCENT")
print("-" * 50)

def create_gradient_descent_animation():
    """Create an animated visualization of gradient descent"""
    
    # Setup the figure
    fig, ax = plt.subplots(figsize=(10, 6))
    x_plot = np.linspace(-5, 3, 100)
    y_plot = cost_function(x_plot)
    
    # Plot the cost function
    ax.plot(x_plot, y_plot, 'b-', linewidth=2, label='Cost Function')
    ax.axvline(x=-1, color='g', linestyle='--', label='Global Minimum')
    ax.set_xlabel('x')
    ax.set_ylabel('f(x)')
    ax.set_title('Gradient Descent Animation')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Initialize the point
    point, = ax.plot([], [], 'ro', markersize=10)
    line, = ax.plot([], [], 'r-', linewidth=1)
    
    # Store the path
    path_x = []
    path_y = []
    
    def init():
        point.set_data([], [])
        line.set_data([], [])
        return point, line
    
    def animate(frame):
        if frame < len(x_history_batch):
            x = x_history_batch[frame]
            y = cost_history_batch[frame]
            
            path_x.append(x)
            path_y.append(y)
            
            point.set_data([x], [y])
            line.set_data(path_x, path_y)
            
            # Update title to show current iteration
            ax.set_title(f'Gradient Descent Animation - Iteration {frame}')
        
        return point, line
    
    # Create animation
    anim = FuncAnimation(fig, animate, init_func=init, frames=len(x_history_batch),
                        interval=200, blit=True, repeat=True)
    
    plt.tight_layout()
    plt.show()
    
    print("Animation created! The red dot shows the current position during gradient descent.")
    return anim

# Create the animation
animation = create_gradient_descent_animation()

# ============================================================================
# 9. COMPARISON TABLE
# ============================================================================

print("\n9. COMPARISON TABLE")
print("-" * 50)

# Create comparison data
comparison_data = {
    'Aspect': [
        'Data Usage',
        'Computational Cost',
        'Memory Usage',
        'Convergence Speed',
        'Convergence Stability',
        'Noise Level',
        'Best Use Case',
        'Learning Rate Sensitivity'
    ],
    'Batch GD': [
        'Entire dataset',
        'High',
        'High',
        'Slow',
        'Very Stable',
        'Low',
        'Small datasets, precise convergence',
        'Low'
    ],
    'Stochastic GD': [
        'Single example',
        'Low',
        'Low',
        'Fast',
        'Unstable',
        'High',
        'Large datasets, online learning',
        'High'
    ],
    'Mini-Batch GD': [
        'Subset of data',
        'Medium',
        'Medium',
        'Medium',
        'Moderate',
        'Medium',
        'Most practical applications',
        'Medium'
    ]
}

# Create DataFrame and display
df_comparison = pd.DataFrame(comparison_data)
print("Comparison of Gradient Descent Types:")
print("=" * 80)
print(df_comparison.to_string(index=False))

# Save comparison table
df_comparison.to_csv('gradient_descent_comparison.csv', index=False)
print("\nComparison table saved to 'gradient_descent_comparison.csv'")

# ============================================================================
# 10. COMPARISON CHART
# ============================================================================

print("\n10. COMPARISON CHART")
print("-" * 50)

# Create radar chart for comparison
fig, ax = plt.subplots(figsize=(10, 8), subplot_kw=dict(projection='polar'))

# Define categories and their scores (1-5 scale)
categories = ['Speed', 'Stability', 'Memory Efficiency', 'Accuracy', 'Scalability']
batch_scores = [2, 5, 2, 5, 2]  # Slow, very stable, high memory, accurate, poor scaling
sgd_scores = [5, 2, 5, 3, 5]    # Fast, unstable, low memory, less accurate, good scaling
mb_scores = [4, 4, 4, 4, 4]     # Balanced scores

# Convert to radians
angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
angles += angles[:1]  # Complete the circle

# Add scores to complete the circle
batch_scores += batch_scores[:1]
sgd_scores += sgd_scores[:1]
mb_scores += mb_scores[:1]

# Plot
ax.plot(angles, batch_scores, 'o-', linewidth=2, label='Batch GD', color='red')
ax.fill(angles, batch_scores, alpha=0.25, color='red')
ax.plot(angles, sgd_scores, 'o-', linewidth=2, label='Stochastic GD', color='blue')
ax.fill(angles, sgd_scores, alpha=0.25, color='blue')
ax.plot(angles, mb_scores, 'o-', linewidth=2, label='Mini-Batch GD', color='green')
ax.fill(angles, mb_scores, alpha=0.25, color='green')

# Set labels
ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories)
ax.set_ylim(0, 5)
ax.set_yticks([1, 2, 3, 4, 5])
ax.set_yticklabels(['1', '2', '3', '4', '5'])

ax.set_title('Gradient Descent Types Comparison (1-5 Scale)', size=15, pad=20)
ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))

plt.tight_layout()
plt.savefig('gradient_descent_radar_chart.png', dpi=300, bbox_inches='tight')
plt.show()

# ============================================================================
# 11. PRACTICAL EXAMPLE: LINEAR REGRESSION
# ============================================================================

print("\n11. PRACTICAL EXAMPLE: LINEAR REGRESSION")
print("-" * 50)

# Generate sample data for linear regression
np.random.seed(42)
X = np.random.randn(100, 1) * 10
y = 3 * X + 2 + np.random.randn(100, 1) * 2

# Standardize the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("Linear Regression with Gradient Descent")
print("True parameters: slope = 3, intercept = 2")
print(f"Data shape: {X.shape}")

# Define linear regression cost function and gradient
def linear_cost_function(theta, X, y):
    """Cost function for linear regression: J(θ) = (1/2m) * Σ(h_θ(x) - y)²"""
    m = len(y)
    h = X @ theta  # hypothesis: h_θ(x) = θ₀ + θ₁x
    cost = (1/(2*m)) * np.sum((h - y)**2)
    return cost

def linear_gradient_function(theta, X, y):
    """Gradient of linear regression cost function"""
    m = len(y)
    h = X @ theta
    gradient = (1/m) * X.T @ (h - y)
    return gradient

# Add bias term to X
X_with_bias = np.column_stack([np.ones((X_scaled.shape[0], 1)), X_scaled])

# Initialize parameters
theta_initial = np.array([[0.0], [0.0]])

# Run gradient descent for linear regression
print("\nRunning Gradient Descent for Linear Regression...")
theta_history = [theta_initial]
cost_history = [linear_cost_function(theta_initial, X_with_bias, y)]

theta = theta_initial.copy()
learning_rate = 0.01
max_iterations = 1000

for i in range(max_iterations):
    gradient = linear_gradient_function(theta, X_with_bias, y)
    theta = theta - learning_rate * gradient
    
    theta_history.append(theta.copy())
    cost_history.append(linear_cost_function(theta, X_with_bias, y))
    
    if i % 100 == 0:
        print(f"Iteration {i}: Cost = {cost_history[-1]:.6f}, Theta = [{theta[0,0]:.4f}, {theta[1,0]:.4f}]")

print(f"\nFinal parameters: intercept = {theta[0,0]:.4f}, slope = {theta[1,0]:.4f}")

# Compare with sklearn
sklearn_model = LinearRegression()
sklearn_model.fit(X_scaled, y)
print(f"Sklearn parameters: intercept = {sklearn_model.intercept_[0]:.4f}, slope = {sklearn_model.coef_[0,0]:.4f}")

# Plot the results
plt.figure(figsize=(15, 5))

# Plot 1: Data and fitted line
plt.subplot(1, 3, 1)
plt.scatter(X_scaled, y, alpha=0.6, label='Data')
x_line = np.linspace(X_scaled.min(), X_scaled.max(), 100).reshape(-1, 1)
x_line_with_bias = np.column_stack([np.ones((100, 1)), x_line])
y_line = x_line_with_bias @ theta
plt.plot(x_line, y_line, 'r-', linewidth=2, label='Gradient Descent')
plt.plot(x_line, sklearn_model.predict(x_line), 'g--', linewidth=2, label='Sklearn')
plt.xlabel('X (standardized)')
plt.ylabel('y')
plt.title('Linear Regression Results')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot 2: Cost function convergence
plt.subplot(1, 3, 2)
plt.plot(cost_history)
plt.xlabel('Iteration')
plt.ylabel('Cost')
plt.title('Cost Function Convergence')
plt.grid(True, alpha=0.3)

# Plot 3: Parameter convergence
plt.subplot(1, 3, 3)
theta_history_array = np.array(theta_history).squeeze()
plt.plot(theta_history_array[:, 0], label='Intercept')
plt.plot(theta_history_array[:, 1], label='Slope')
plt.axhline(y=sklearn_model.intercept_[0], color='r', linestyle='--', alpha=0.7)
plt.axhline(y=sklearn_model.coef_[0,0], color='g', linestyle='--', alpha=0.7)
plt.xlabel('Iteration')
plt.ylabel('Parameter Value')
plt.title('Parameter Convergence')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('linear_regression_gradient_descent.png', dpi=300, bbox_inches='tight')
plt.show()

# ============================================================================
# 12. SUMMARY AND CONCLUSIONS
# ============================================================================

print("\n12. SUMMARY AND CONCLUSIONS")
print("-" * 50)

print("""
Key Takeaways:
--------------

1. Gradient Descent is a fundamental optimization algorithm in machine learning
2. Three main types offer different trade-offs:
   - Batch GD: Most accurate but slowest
   - Stochastic GD: Fastest but most noisy
   - Mini-Batch GD: Best balance for most applications

3. Learning rate is crucial for convergence
4. The algorithm works by following the negative gradient direction
5. Practical applications include linear regression, neural networks, and more

Best Practices:
--------------
- Start with a small learning rate
- Use mini-batch gradient descent for most applications
- Monitor convergence and adjust hyperparameters
- Consider using adaptive learning rates (Adam, RMSprop)
- Scale your data for better convergence

Files Created:
--------------
- cost_function.png: Basic cost function visualization
- gradient_descent_comparison.png: Comparison of all three types
- gradient_descent_radar_chart.png: Radar chart comparison
- linear_regression_gradient_descent.png: Practical example
- gradient_descent_comparison.csv: Detailed comparison table
""")

print("\n" + "=" * 80)
print("GRADIENT DESCENT TUTORIAL COMPLETE!")
print("=" * 80)
