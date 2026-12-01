# MLQL (Machine Learning Quality of Life Library)

**MLQL** is a zero-config Python library designed to eliminate the boilerplate code in data science and machine learning workflows. 

Built on top of Scikit-learn, it abstracts away repetitive tasks like `train_test_split`, `fit`, and `predict`. With just one line of code, you can train a model, run diagnostic checks, and generate beautiful, presentation-ready visualizations.

## Installation

```bash
pip install mlql
```
## Features

- **One-Line Analysis:** Just pass your features and target; MLQL handles the rest.
- **Automated Diagnostics:** The built-in engine warns you in the terminal if your model is overfitting, underfitting, or experiencing a data leak (overconfidence).
- **Automated Visualizations:** Generate dark-themed ROC curves, F1 heatmaps, and R² scatter plots with a single command.
- **Safe Defaults:** Instead of Scikit-learn's default parameters (like infinite depth trees), MLQL initializes 8 core algorithms with "safe hyperparameters" to prevent overfitting right out of the box.

## API Reference & Methods

MLQL automatically handles the `train_test_split`, `fit` processes, and diagnostic checks under the hood. Just call the visualization method you need!

### F1 & ROC Plots

**Logistic Regression**
- `mlql.lreg.show_roc(X, y)`
- `mlql.lreg.show_f1(X, y)`

**Random Forest Classifier**
- `mlql.rfc.show_roc(X, y)`
- `mlql.rfc.show_f1(X, y)`

**Support Vector Classifier (SVC)**
- `mlql.svc.show_roc(X, y)`
- `mlql.svc.show_f1(X, y)`

**K-Nearest Neighbors (KNN)**
- `mlql.knn.show_roc(X, y)`
- `mlql.knn.show_f1(X, y)`

**Gradient Boosting Classifier**
- `mlql.gbc.show_roc(X, y)`
- `mlql.gbc.show_f1(X, y)`

**Decision Tree Classifier**
- `mlql.dtree.show_roc(X, y)`
- `mlql.dtree.show_f1(X, y)`

---

### R² Plots

**Linear Regression**
- `mlql.linreg.show_r2(X, y)`

**Random Forest Regressor**
- `mlql.rfr.show_r2(X, y)`