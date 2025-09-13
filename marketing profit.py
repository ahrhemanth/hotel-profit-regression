import numpy as np
import matplotlib.pyplot as plt
import copy
import math
import pandas as pd

# ========== Load Dataset from CSV ==========
data = pd.read_csv("hotels.csv")
x_train = np.array(data["Marketing_Spend"], dtype=float)
y_train = np.array(data["Monthly_Profit"], dtype=float)

# ========== Cost Function ==========
def compute_cost(x, y, w, b): 
    m = x.shape[0]
    cost_sum = 0
    for i in range(m): 
        f_wb = w * x[i] + b
        cost_sum += (f_wb - y[i]) ** 2
    total_cost = (1 / (2 * m)) * cost_sum
    return total_cost

# ========== Gradient Computation ==========
def compute_gradient(x, y, w, b): 
    m = x.shape[0]
    dj_dw = 0
    dj_db = 0
    for i in range(m):
        f_wb = w * x[i] + b
        dj_dw += (f_wb - y[i]) * x[i]
        dj_db += (f_wb - y[i])
    dj_dw /= m
    dj_db /= m
    return dj_dw, dj_db

# ========== Gradient Descent ==========
def gradient_descent(x, y, w_in, b_in, cost_function, gradient_function, alpha, num_iters):
    J_history = []
    w_history = []
    w = copy.deepcopy(w_in)
    b = b_in

    for i in range(num_iters):
        dj_dw, dj_db = gradient_function(x, y, w, b)
        w -= alpha * dj_dw
        b -= alpha * dj_db

        cost = cost_function(x, y, w, b)
        J_history.append(cost)

        if i % math.ceil(num_iters / 10) == 0:
            w_history.append(w)
            print(f"Iteration {i:4}: Cost {cost:8.4f}, w: {w:.4f}, b: {b:.4f}")

    return w, b, J_history, w_history

# ========== Run Gradient Descent ==========
initial_w = 0
initial_b = 0
iterations = 1000
alpha = 0.001  # slightly larger learning rate

w_final, b_final, J_hist, w_hist = gradient_descent(
    x_train, y_train, initial_w, initial_b, 
    compute_cost, compute_gradient, alpha, iterations
)

print("\nFinal parameters:")
print(f"w = {w_final:.4f}")
print(f"b = {b_final:.4f}")
print(f"Final cost = {J_hist[-1]:.4f}")

# ========== Prediction Function ==========
def predict(x, w, b):
    return w * x + b

# Example predictions
new_values = [60, 80, 100, 120]   # marketing spend in 1000s
for val in new_values:
    profit = predict(val, w_final, b_final)
    print(f"Predicted profit for Marketing Spend = {val}k : {profit:.2f}k")

# ========== Plot Cost Function ==========
plt.plot(range(len(J_hist)), J_hist)
plt.xlabel("Iterations")
plt.ylabel("Cost")
plt.title("Cost Function Convergence")
plt.show()

# ========== Plot Data and Regression Line ==========
plt.scatter(x_train, y_train, color='blue', label='Training Data')
plt.plot(x_train, w_final * x_train + b_final, color='red', label='Regression Line')
plt.xlabel("Marketing Spend (in $1000)")
plt.ylabel("Monthly Profit (in $1000)")
plt.title("Hotel Profit Prediction")
plt.legend()
plt.show()
