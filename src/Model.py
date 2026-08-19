import numpy as np

def predict(X,w,b):
    return X @ w + b

def compute_cost(X,y,w,b):
    predictions = predict(X,w,b)
    errors = predictions - y
    cost = 0.5 * np.mean(errors ** 2)
    return cost

def compute_gradient(X,y,w,b):
    predictions = predict(X, w, b)
    errors = predictions - y
    m = X.shape[0]
    dj_dw = (1/m) * (X.T @ errors)
    dj_db = np.mean(errors)
    return dj_dw , dj_db

def gradient_descent(X,y,w,b,alpha,num_iters):
    cost_history = []
    parameters_history = [(np.zeros(X.shape[1]), 0.0)]
    cost_history.append(compute_cost(X,y,w,b))
    for i in range(num_iters):
        dj_dw , dj_db = compute_gradient(X,y,w,b)
        w = w - alpha * dj_dw
        b = b - alpha * dj_db
        parameters_history.append((w.copy(),b))
        cost_history.append(compute_cost(X,y,w,b))
    return w ,b ,parameters_history ,cost_history
