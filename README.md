# House Price Prediction — V1

A machine learning project that predicts California house prices using Linear Regression implemented with NumPy.

This project was built from scratch to understand the mathematical and computational foundations behind Linear Regression and Gradient Descent rather than relying on a pre-built machine learning model.

## Project Overview

The goal of this project is to predict the median house value of California districts using numerical features such as:

- Median income
- House age
- Average number of rooms
- Average number of bedrooms
- Population
- Average household size
- Geographic location

The project was implemented in two environments:

- PyCharm — organized Python implementation
- JupyterLab — step-by-step experimentation, analysis, and visualization

## Dataset

The project uses the California Housing Dataset.

The dataset contains information about California districts, with several numerical features used to predict the median house value.

The target variable is the district's median house value.

## Machine Learning Approach

The project implements Linear Regression from scratch using NumPy.

The model follows the equation:

$$
\hat{y} = Xw + b
$$

where:

- $X$ represents the input features
- $w$ represents the learned weights
- $b$ represents the bias
- $\hat{y}$ represents the predicted house prices

### Cost Function

The model uses the Mean Squared Error-based cost function:

$$
J(w,b) = \frac{1}{2m}\sum_{i=1}^{m}(\hat{y}^{(i)}-y^{(i)})^2
$$

where:

- $m$ is the number of training examples
- $\hat{y}$ is the prediction
- $y$ is the actual target value

### Gradient Descent

The parameters are optimized using Gradient Descent.

The parameters are repeatedly updated according to:

$$
w := w-\alpha\frac{\partial J}{\partial w}
$$

$$
b := b-\alpha\frac{\partial J}{\partial b}
$$

where $\alpha$ is the learning rate.

Feature scaling is used before Gradient Descent to put the features on comparable numerical scales and improve optimization stability.

## Project Workflow

The project follows a complete machine learning workflow:

1. Load the dataset
2. Explore the data
3. Analyze the features
4. Prepare the data
5. Split the data into training and testing sets
6. Standardize the features
7. Initialize model parameters
8. Set the learning rate and number of iterations
9. Implement Gradient Descent
10. Monitor the cost during training
11. Generate predictions
12. Evaluate the model
13. Visualize the results

## Visualizations

The Jupyter Notebook contains visualizations used to understand:

- The dataset
- Feature distributions
- The training process
- Cost reduction during Gradient Descent
- Model predictions
- Model performance

The generated figures are also included in the repository so the results can be viewed without running the notebook.

## Project Structure

`text
House-Price-Prediction-V1/
│
├── src/
│   ├── Main.py
│   ├── Preprocessing.py
│   ├── Model.py
│   ├── Evaluation.py
│   └── Visualization.py
│
├── images/
│   ├── Learning Curve
│   └── Feature & Target
|   |__ Predicted Vs Actual
|   |__ Histogram For Feature Distribution
│
├── House_Price_Prediction.ipynb
├── README.md
├── requirements.txt
└── .gitignore

## Source Code

## Dataset

This project uses the Breast Cancer Wisconsin Diagnostic Dataset provided through Scikit-learn's built-in load_breast_cancer() dataset loader.

The dataset contains 569 samples and 30 numerical features used to classify tumors as malignant or benign.

The dataset is loaded directly through Scikit-learn, so no external dataset file is required in the repository.

The src/ directory contains the main Python implementation:

- **Main.py** — runs the complete machine learning workflow.
- **Preprocessing.py** — handles data loading, preparation, splitting, and feature scaling.
- **Model.py** — contains the Linear Regression model and Gradient Descent implementation.
- **Evaluation.py** — calculates and displays model evaluation results.
- **Visualization.py** — contains functions for generating the project's visualizations.

## Notebook

**House_Price_Prediction.ipynb** contains the same project implemented interactively in JupyterLab, with explanations, experiments, calculations, and visualizations.

## Images

The images/ directory contains the figures generated during the project, allowing the results to be viewed directly from the repository.

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- JupyterLab

## Main Concepts Practiced

This project focuses on understanding the foundations of machine learning, including:

- Feature and target variables
- Training and testing data
- Feature scaling
- Linear Regression
- Cost functions
- Partial derivatives
- Gradients
- Gradient Descent
- Learning rate
- Model parameters
- Predictions
- Model evaluation
- Data visualization

## Running the Project

### 1. Clone the Repository

`bash
git clone <your-repository-url>
cd House-Price-Prediction-V1

## Running the Project

### 2. Create a Virtual Environment

python -m venv .venv

### 3. Install the Dependencies

bash
pip install -r requirements.txt

### 4. Run the Python Implementation

Open the project in PyCharm and run Main.py according to the project structure.

### 5. Run the Jupyter Notebook

Launch JupyterLab:

`bash
jupyter lab

Then open:

`House_Price_Prediction.ipynb`

## Purpose of the Project

This project is primarily educational.

The main objective was to understand what happens behind the scenes when a Linear Regression model is trained using Gradient Descent.

Instead of treating the algorithm as a black box, the project implements the core mathematical operations using NumPy.

## Future Improvements

Possible future improvements include:

- Comparing the from-scratch implementation with Scikit-learn
- Trying different regression algorithms
- Improving feature engineering
- Performing more detailed model evaluation
- Experimenting with different learning rates
- Comparing different numbers of Gradient Descent iterations

## Author

Hussein Walid

Computer Science Student  
Aspiring AI Engineer