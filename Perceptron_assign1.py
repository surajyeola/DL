# Implement a Perceptron from Scratch
# Implement a single-layer perceptron using NumPy.
# Train it on linearly separable data(e.g.,AND/OR gate or synthetic dataset).
# Visualize decision boundary.

import numpy as np 
import matplotlib.pyplot as plt 
 
# Step 1: Create training data (OR Gate) 
X = np.array([[0,0], 
              [0,1], 
              [1,0], 
              [1,1]])   # inputs 
y = np.array([0, 1, 1, 1])  # OR gate outputs 
 
# Step 2: Initialize parameters 
weights = np.random.rand(2)   # two inputs 
bias = np.random.rand(1) 
lr = 0.1   # learning rate 
epochs = 20 
 
# Step 3: Activation function (step function) 
def step_function(z): 
    return 1 if z >= 0 else 0 
 
# Step 4: Training loop 
for epoch in range(epochs): 
    for i in range(len(X)): 
        z = np.dot(X[i], weights) + bias 
        y_pred = step_function(z) 
         
        error = y[i] - y_pred 
         
        # Update rule 
        weights += lr * error * X[i] 
        bias += lr * error 
 
# Step 5: Print final weights and bias 
print("Final weights:", weights) 
print("Final bias:", bias) 

# Step 6: Visualization 
x1 = np.linspace(-0.5, 1.5, 50) 
x2 = -(weights[0]*x1 + bias) / weights[1]   # decision boundary 
plt.scatter(X[:,0], X[:,1], c=y, cmap="bwr", s=100, edgecolors='k') 
plt.plot(x1, x2, 'g--') 
plt.title("Perceptron Decision Boundary (OR gate)") 
plt.xlabel("x1")
plt.ylabel("x2") 
plt.show() 