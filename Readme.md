# AI Distillation Column Surrogate Model

This project implements a machine learning surrogate model for binary ethanol-water distillation column simulation. The model predicts distillate purity and reboiler duty based on operating conditions.

## Overview

The surrogate model is trained on synthetic data that follows physical trends and constraints of distillation, including:

- Reflux ratio vs purity relationship
- Reboiler duty requirements
- Azeotropic limitations
- Mass balance constraints

## Files

- `Binary_Distillation.ipynb` - Main Jupyter notebook with model development
- `binary_distillation.py` - Python module with core functions
- `distillation_data.csv` - Generated training dataset
- `AI Distillation Column Surrogate Model.pdf` - Project documentation

## Model Features

Input variables:

- Reflux Ratio (R)
- Boilup Ratio (B)
- Feed composition ($x_F$)
- Feed flowrate (F)

Output predictions:

- Distillate purity ($x_D$)
- Reboiler duty ($Q_R$)

## Models Implemented

- Random Forest
- XGBoost
- Artificial Neural Network (ANN)
- Polynomial Regression

## Key Capabilities

1. Interpolation within training range
2. Limited extrapolation capabilities
3. Physical consistency checks
4. Optimization for minimum reboiler duty
5. Uncertainty quantification
6. Sensitivity analysis

## Usage

The main notebook demonstrates:

```python
# Load and preprocess data
df = pd.read_csv('distillation_data.csv')
X = df[['Reflux_Ratio', 'Boilup_Ratio', 'Feed_x', 'Feed_Flow']]
y = df[['Distillate_Purity', 'Reboiler_Duty']]

# Train model
model = MLPRegressor()
model.fit(X_train_scaled, y_train)

# Make predictions
y_pred = model.predict(X_test_scaled)




Results
The best performing model (ANN) achieves:

MAE on distillate purity: ~0.02
R² on reboiler duty: >0.99
Physically consistent predictions
Reliable optimization capabilities


Dependencies
Python 3.7+
NumPy
Pandas
Scikit-learn
XGBoost
TensorFlow/Keras
Matplotlib
Seaborn
```
