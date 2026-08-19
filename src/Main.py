# from Data import X , y
from Preprocessing import *
from Model import predict , compute_cost , gradient_descent
from Evaluation import mean_absolute_error , mean_squared_error
import numpy as np
from Visualization import plot_cost , plot_feature_target , plot_predictions , plot_distribution


df = load_data("data/house_data.csv")
inspect_data(df)
df = handle_missing_values(df,"Price")
print(df.head(10))
print(df.shape)
X , y = split_features_target(df,"Price")

X_SCALING = True
if X_SCALING:
    X , mean , std = feature_scaling(X)


# w = np.array([0.0,0.0,0.0])
w = np.zeros(X.shape[1])
b = 0.0
alpha = 0.1
iterations = 200

w ,b , parameters_history , cost_history  = gradient_descent(X,y,w,b,alpha,iterations)
predictions = predict(X,w,b)

for i , ((w,b),cost) in enumerate(zip(parameters_history,cost_history)) :
    if i%10==0:
      print(f"Iteration : {i:2d} | w={w} , b={b:.4f} | Cost={cost:.6f}")

print(f"The final parameters are w={w} , b={b}")
print(f"The final cost is {compute_cost(X,y,w,b)}")
print(f"The final Predictions are {predictions}")
print(f"The True Targets are {y}")
print(f"The Mean Squared Error is {mean_squared_error(y,predictions)} ")
print(f"The Mean Absolute Error is {mean_absolute_error(y,predictions)} ")
plot_cost(cost_history)
plot_feature_target(df,"Area","Price")
plot_predictions(y,predictions)
plot_distribution(df,"Area")

# new_house = np.array([40])
# new_house_scaled = (new_house - mean) / std
# print(f"The prediction of a new house of size 40 m2 is {predict(new_house_scaled,w,b)}")

# new_house = np.array([90,3,17])
# new_house_scaled = (new_house - mean) / std
# print(f"The prediction of a new house of size 40 m2 is {predict(new_house_scaled,w,b)}")

# new_house = np.array([1000,3,10])
# scaled_new_house = new_sample_scaling(new_house,mean,std)
# print(f"The prediction of the new house price of Size 1000 m2 , 3 Rooms and 10 years-old is {predict(scaled_new_house,w,b)} ")
