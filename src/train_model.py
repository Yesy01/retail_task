
import numpy as np
import pickle
import time
import os
import warnings
warnings.filterwarnings('ignore')


# ============================================================
# Baseline Model
# ============================================================
def baseline_r2(y_train, y_val):
    baseline_pred = np.full_like(y_val, np.mean(y_train))
    ss_res = np.sum((y_val - baseline_pred) ** 2)
    ss_tot = np.sum((y_val - np.mean(y_val)) ** 2)
    return 1 - ss_res / ss_tot if ss_tot > 0 else 0


# ============================================================
# Linear Regression
# ============================================================
class RetailLinearRegression:
    def __init__(self, regularization=1e-6):
        self.regularization = regularization
        self.weights = None
        self.is_fitted = False

    def add_intercept(self, X):
        return np.column_stack([np.ones(X.shape[0]), X])

    def fit(self, X, y):
        X_i = self.add_intercept(X)
        n = X_i.shape[1]
        XtX = X_i.T @ X_i
        reg = self.regularization * np.eye(n)
        reg[0, 0] = 0
        Xty = X_i.T @ y
        self.weights = np.linalg.solve(XtX + reg, Xty)
        self.is_fitted = True
        return self

    def predict(self, X):
        if not self.is_fitted:
            raise ValueError("Model not fitted")
        return self.add_intercept(X) @ self.weights

    def score(self, X, y):
        y_pred = self.predict(X)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        return 1 - ss_res / ss_tot if ss_tot > 0 else 0


# ============================================================
# Polynomial Regression
# ============================================================
class RetailPolynomialRegression:
    def __init__(self, degree=2, max_features=10, regularization=1e-6):
        self.degree = degree
        self.max_features = max_features
        self.linear_model = RetailLinearRegression(regularization=regularization)
        self.selected_features = None
        self.is_fitted = False

    def select_top_features(self, X, y):
        corrs = []
        for i in range(X.shape[1]):
            try:
                corrs.append(abs(np.corrcoef(X[:, i], y)[0, 1]))
            except Exception:
                corrs.append(0)
        self.selected_features = np.argsort(corrs)[-self.max_features:]

    def transform_features(self, X):
        feats = [X]
        if self.selected_features is None:
            return X
        X_sel = X[:, self.selected_features]
        for i in range(X_sel.shape[1]):
            poly = np.clip(X_sel[:, i] ** 2, -1e6, 1e6)
            feats.append(poly.reshape(-1, 1))
        return np.hstack(feats)

    def fit(self, X, y):
        self.select_top_features(X, y)
        X_poly = self.transform_features(X)
        self.linear_model.fit(X_poly, y)
        self.is_fitted = True
        return self

    def predict(self, X):
        X_poly = self.transform_features(X)
        return self.linear_model.predict(X_poly)

    def score(self, X, y):
        y_pred = self.predict(X)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        return 1 - ss_res / ss_tot if ss_tot > 0 else 0


# ============================================================
# Ridge Regression
# ============================================================
class RetailRidgeRegression:
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.weights = None
        self.is_fitted = False

    def add_intercept(self, X):
        return np.column_stack([np.ones(X.shape[0]), X])

    def fit(self, X, y):
        X_i = self.add_intercept(X)
        n = X_i.shape[1]
        XtX = X_i.T @ X_i
        reg = self.alpha * np.eye(n)
        reg[0, 0] = 0
        Xty = X_i.T @ y
        self.weights = np.linalg.solve(XtX + reg, Xty)
        self.is_fitted = True
        return self

    def predict(self, X):
        return self.add_intercept(X) @ self.weights

    def score(self, X, y):
        y_pred = self.predict(X)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        return 1 - ss_res / ss_tot if ss_tot > 0 else 0


# ============================================================
# Lasso Regression (subsample + early stopping)
# ============================================================
class RetailLassoRegression:
    def __init__(self, alpha=0.01, max_iters=100, tol=1e-4, subsample=50000):
        self.alpha = alpha
        self.max_iters = max_iters
        self.tol = tol
        self.subsample = subsample
        self.weights = None
        self.is_fitted = False

    def add_intercept(self, X):
        return np.column_stack([np.ones(X.shape[0]), X])

    def soft_threshold(self, rho, lam):
        if rho < -lam:
            return rho + lam
        elif rho > lam:
            return rho - lam
        else:
            return 0.0

    def fit(self, X, y):
        X_i = self.add_intercept(X)
        n, d = X_i.shape
        # subsample if dataset is huge
        if self.subsample and n > self.subsample:
            idx = np.random.choice(n, self.subsample, replace=False)
            X_i, y = X_i[idx], y[idx]
        self.weights = np.zeros(d)

        for it in range(self.max_iters):
            old_w = self.weights.copy()
            for j in range(d):
                X_j = X_i[:, j]
                y_pred = X_i @ self.weights
                rho = X_j @ (y - y_pred + self.weights[j] * X_j)
                self.weights[j] = self.soft_threshold(rho, self.alpha) / (X_j @ X_j)
            if np.max(np.abs(self.weights - old_w)) < self.tol:
                break
        self.is_fitted = True
        return self

    def predict(self, X):
        return self.add_intercept(X) @ self.weights

    def score(self, X, y):
        y_pred = self.predict(X)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        return 1 - ss_res / ss_tot if ss_tot > 0 else 0


# ============================================================
# Training Utility
# ============================================================
def evaluate_model(model, X_train, y_train, X_val, y_val, name):
    start = time.time()
    model.fit(X_train, y_train)
    train_r2 = model.score(X_train, y_train)
    val_r2 = model.score(X_val, y_val)
    print(f"{name}: Train R²={train_r2:.4f}, Val R²={val_r2:.4f}, Time={time.time()-start:.2f}s")
    return model


# ============================================================
# Main
# ============================================================
def main():
    print("TRAINING RETAIL MODELS")
 

    # Load preprocessed data
    X_train = np.load("data/processed/X_train_scaled.npy")
    y_train = np.load("data/processed/y_train.npy")
    X_val = np.load("data/processed/X_val_scaled.npy")
    y_val = np.load("data/processed/y_val.npy")

    results = {}

    # 0. Baseline
    baseline_pred = np.full_like(y_val, np.mean(y_train))
    baseline_r2 = 1 - np.sum((y_val - baseline_pred)**2) / np.sum((y_val - np.mean(y_val))**2)
    print(f"\n[0] Baseline")
    print(f"Baseline R²={baseline_r2:.4f}")
    results["Baseline"] = baseline_r2

    # 1. Linear Regression
    linear = RetailLinearRegression(regularization=1e-6).fit(X_train, y_train)
    results["Linear"] = evaluate_model(linear, X_train, y_train, X_val, y_val, "Linear")

    # 2. Polynomial Regression
    poly = RetailPolynomialRegression(degree=2, max_features=20).fit(X_train, y_train)
    results["Polynomial"] = evaluate_model(poly, X_train, y_train, X_val, y_val, "Polynomial")

    # 3. Ridge Regression
    best_r2 = -1e9
    best_alpha = None
    best_ridge = None
    for alpha in [0.01, 0.1, 1, 10, 100]:
        ridge = RetailRidgeRegression(alpha=alpha).fit(X_train, y_train)
        r2 = ridge.score(X_val, y_val)
        print(f" Ridge(alpha={alpha}): Val R²={r2:.4f}")
        if r2 > best_r2:
            best_r2, best_alpha, best_ridge = r2, alpha, ridge
    print(f" Best Ridge alpha selected: Val R²={best_r2:.4f}")
    results["Ridge"] = best_r2

    # 4. Lasso Regression
    lasso = RetailLassoRegression(alpha=0.01, max_iters=200).fit(X_train, y_train)
    results["Lasso"] = evaluate_model(lasso, X_train, y_train, X_val, y_val, "Lasso")

    # Save all models consistently
    os.makedirs("models", exist_ok=True)
    models = {
        "linear": linear,
        "polynomial": poly,
        "ridge": best_ridge,
        "lasso": lasso
    }
    with open("models/regression_models.pkl", "wb") as f:
        pickle.dump(models, f)

    with open("models/regression_model_final.pkl", "wb") as f:
        pickle.dump(best_ridge, f)

    # Save results
    os.makedirs("results", exist_ok=True)
    with open("results/training_results.pkl", "wb") as f:
        pickle.dump(results, f)

    print("\n All models trained and saved!")


if __name__ == "__main__":
    main()
