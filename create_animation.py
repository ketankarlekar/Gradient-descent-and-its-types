"""
Create an animated GIF showing gradient descent movement
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.animation import PillowWriter

def cost_function(x):
    """Sample cost function: f(x) = x^2 + 2x + 1"""
    return x**2 + 2*x + 1

def gradient_function(x):
    """Derivative of the cost function: f'(x) = 2x + 2"""
    return 2*x + 2

def batch_gradient_descent(cost_func, gradient_func, initial_x, learning_rate=0.1, max_iterations=50):
    """Run batch gradient descent and return history"""
    x = initial_x
    x_history = [x]
    cost_history = [cost_func(x)]
    
    for i in range(max_iterations):
        gradient = gradient_func(x)
        x_new = x - learning_rate * gradient
        x_history.append(x_new)
        cost_history.append(cost_func(x_new))
        
        if abs(x_new - x) < 1e-6:
            break
        x = x_new
    
    return x_history, cost_history

# Run gradient descent
x_history, cost_history = batch_gradient_descent(
    cost_function, gradient_function, initial_x=2.0, learning_rate=0.1
)

# Create animation
fig, ax = plt.subplots(figsize=(10, 6))

# Plot the cost function
x_plot = np.linspace(-5, 3, 100)
y_plot = cost_function(x_plot)
ax.plot(x_plot, y_plot, 'b-', linewidth=2, label='Cost Function')
ax.axvline(x=-1, color='g', linestyle='--', label='Global Minimum')
ax.set_xlabel('x')
ax.set_ylabel('f(x)')
ax.set_title('Gradient Descent Animation')
ax.legend()
ax.grid(True, alpha=0.3)

# Initialize the point and path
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
    if frame < len(x_history):
        x = x_history[frame]
        y = cost_history[frame]
        
        path_x.append(x)
        path_y.append(y)
        
        point.set_data([x], [y])
        line.set_data(path_x, path_y)
        
        # Update title to show current iteration
        ax.set_title(f'Gradient Descent Animation - Iteration {frame}')
    
    return point, line

# Create animation
anim = animation.FuncAnimation(fig, animate, init_func=init, frames=len(x_history),
                              interval=300, blit=True, repeat=True)

# Save as GIF
writer = PillowWriter(fps=3)
anim.save('gradient_descent_animation.gif', writer=writer)

print("Animation saved as 'gradient_descent_animation.gif'")
print("The red dot shows the current position during gradient descent.")
print("The red line shows the path taken by the algorithm.")

plt.show()
