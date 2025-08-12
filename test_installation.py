"""
Test script to verify all dependencies are installed and working
"""

def test_imports():
    """Test all required imports"""
    print("Testing imports...")
    
    try:
        import numpy as np
        print("✓ NumPy imported successfully")
    except ImportError:
        print("✗ NumPy not found")
        return False
    
    try:
        import matplotlib.pyplot as plt
        print("✓ Matplotlib imported successfully")
    except ImportError:
        print("✗ Matplotlib not found")
        return False
    
    try:
        import seaborn as sns
        print("✓ Seaborn imported successfully")
    except ImportError:
        print("✗ Seaborn not found")
        return False
    
    try:
        import pandas as pd
        print("✓ Pandas imported successfully")
    except ImportError:
        print("✗ Pandas not found")
        return False
    
    try:
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import LinearRegression
        print("✓ Scikit-learn imported successfully")
    except ImportError:
        print("✗ Scikit-learn not found")
        return False
    
    try:
        from matplotlib.animation import FuncAnimation
        print("✓ Matplotlib animation imported successfully")
    except ImportError:
        print("✗ Matplotlib animation not found")
        return False
    
    return True

def test_basic_functionality():
    """Test basic functionality"""
    print("\nTesting basic functionality...")
    
    import numpy as np
    import matplotlib.pyplot as plt
    
    # Test numpy
    x = np.linspace(-5, 5, 100)
    y = x**2
    print("✓ NumPy array operations work")
    
    # Test matplotlib
    plt.figure(figsize=(6, 4))
    plt.plot(x, y)
    plt.title("Test Plot")
    plt.close()  # Close to avoid displaying
    print("✓ Matplotlib plotting works")
    
    # Test gradient descent function
    def cost_function(x):
        return x**2 + 2*x + 1
    
    def gradient_function(x):
        return 2*x + 2
    
    x = 2.0
    learning_rate = 0.1
    
    for i in range(10):
        gradient = gradient_function(x)
        x = x - learning_rate * gradient
    
    print(f"✓ Gradient descent works (final x: {x:.4f})")
    
    return True

def main():
    """Main test function"""
    print("=" * 50)
    print("GRADIENT DESCENT TUTORIAL - INSTALLATION TEST")
    print("=" * 50)
    
    # Test imports
    if not test_imports():
        print("\n❌ Some imports failed. Please install missing packages:")
        print("pip install numpy matplotlib seaborn pandas scikit-learn")
        return
    
    # Test functionality
    if not test_basic_functionality():
        print("\n❌ Basic functionality test failed.")
        return
    
    print("\n✅ All tests passed! You're ready to run the gradient descent tutorial.")
    print("\nNext steps:")
    print("1. Run: python gradient_descent_tutorial.py")
    print("2. Or run individual scripts:")
    print("   - python create_animation.py")
    print("   - python comparison_analysis.py")
    print("3. Or open gradient_descent_notebook.ipynb in Jupyter/Colab")

if __name__ == "__main__":
    main()
