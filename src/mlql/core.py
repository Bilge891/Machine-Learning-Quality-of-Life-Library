import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, auc, classification_report, r2_score
import pandas as pd

class AutoModel:
    def __init__(self, model, task="clf"):
        self.model = model
        self.task = task 

    def _auto_run(self, X, y):
        """Automated training and diagnostic engine hidden from the user"""
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        self.model.fit(X_train, y_train)
        
        train_score = self.model.score(X_train, y_train)
        test_score = self.model.score(X_test, y_test)
        
        print("-" * 50)
        print(f"[{self.model.__class__.__name__}] Analiz Raporu:")
        print(f"Training Score: {train_score:.3f} | Testing Score: {test_score:.3f}")
        
        gap = train_score - test_score
        if train_score >= 0.99 and test_score >= 0.99:
            print("OVERCONFIDENT: The scores are suspiciously high. There might be data leakage.")
        elif gap > 0.15:
            print("OVERFITTING: The model has memorized the data! Its failing the test.)")
        elif train_score < 0.60 and test_score < 0.60:
            print("UNDERFITTING: The model is failing to learn the pattern. Either the data or the model is too simple.")
        else:
            print("HEALTHY: Balanced learning; no over or underfitting.")
        print("-" * 50)
            
        return X_test, y_test

    def show_roc(self, X, y):
        if self.task != "clf":
            raise ValueError("The ROC curve is exclusively for classification models.")
            
        X_test, y_test = self._auto_run(X, y)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        
        plt.figure(figsize=(6, 5))
        plt.plot(fpr, tpr, color='#00F0FF', lw=2, label=f'AUC = {auc(fpr, tpr):.3f}')
        plt.plot([0, 1], [0, 1], color='gray', linestyle='--')
        plt.title(f"{self.model.__class__.__name__} - ROC Analizi")
        plt.legend(loc="lower right")
        plt.grid(alpha=0.2)
        plt.show()

    def show_f1(self, X, y):
        if self.task != "clf":
            raise ValueError("The F1 score is only for classification models.")
            
        X_test, y_test = self._auto_run(X, y)
        y_pred = self.model.predict(X_test)
        
        rapor = classification_report(y_test, y_pred, output_dict=True)
        df_rapor = pd.DataFrame(rapor).iloc[:-1, :].T
        
        plt.figure(figsize=(7, 4))
        sns.heatmap(df_rapor, annot=True, cmap="Purples", fmt=".2f", vmin=0, vmax=1)
        plt.title(f"{self.model.__class__.__name__} - Classification Report")
        plt.show()

    def show_r2(self, X, y):
        if self.task != "reg":
            raise ValueError("The R² plot is only for regression models.")
            
        X_test, y_test = self._auto_run(X, y)
        y_pred = self.model.predict(X_test)
        
        plt.figure(figsize=(6, 5))
        plt.scatter(y_test, y_pred, alpha=0.5, color='teal')
        plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
        plt.title(f"{self.model.__class__.__name__} - Actual vs. Predicted (R²: {r2_score(y_test, y_pred):.3f})")
        plt.grid(alpha=0.2)
        plt.show()