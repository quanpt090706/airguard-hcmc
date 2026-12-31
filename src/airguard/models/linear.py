"""Ridge, Lasso và SVR dùng nhãn chuẩn hóa."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.linear_model import Lasso, Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.svm import SVR

RIDGE_CANDIDATES = [{"alpha": alpha} for alpha in (0.1, 1, 10, 100, 1000, 10000)]
LASSO_CANDIDATES = [
    {"alpha": alpha, "max_iter": 10000}
    for alpha in (0.001, 0.003, 0.01, 0.03, 0.1, 0.3)
]
SVR_CANDIDATES = [
    {"kernel": "rbf", "C": c, "epsilon": epsilon}
    for c in (0.1, 1, 10)
    for epsilon in (0.05, 0.1, 0.2)
]


def choose_best(model_class, X_train, Y_train, X_val, Y_val, candidates: list[dict]):
    """Chọn cấu hình có MAE nhỏ nhất trên nhãn Validation chuẩn hóa."""
    trials = []
    best_model = None
    best_score = None
    for params in candidates:
        model = model_class(**params)
        started = perf_counter()
        model.fit(X_train, Y_train)
        elapsed = perf_counter() - started
        score = mean_absolute_error(Y_val, model.predict(X_val))
        trials.append({"params": params, "val_mae_scaled": float(score), "fit_seconds": elapsed})
        if best_score is None or score < best_score:
            best_model = model
            best_score = score
    if best_model is None:
        raise ValueError("Danh sách candidates không được rỗng")
    return best_model, trials


def fit_ridge(X_train, Y_train, X_val, Y_val, candidates: list[dict]):
    """Fit Ridge đa đầu ra và trả model tốt nhất cùng lịch sử thử."""
    return choose_best(Ridge, X_train, Y_train, X_val, Y_val, candidates)


def fit_lasso(X_train, Y_train, X_val, Y_val, candidates: list[dict]):
    """Fit Lasso đa đầu ra và trả model tốt nhất cùng lịch sử thử."""
    return choose_best(Lasso, X_train, Y_train, X_val, Y_val, candidates)


def fit_svr(X_train, y_train, X_val, y_val, candidates: list[dict]):
    """Fit SVR cho một chất và trả model tốt nhất cùng lịch sử thử."""
    return choose_best(SVR, X_train, y_train, X_val, y_val, candidates)


def predict_concentration(models: list, X_scaled, scaler_y) -> np.ndarray:
    """Ghép ba cột đúng thứ tự rồi đổi dự báo về đơn vị nồng độ."""
    if len(models) == 1:
        scaled = np.asarray(models[0].predict(X_scaled))
    else:
        scaled = np.column_stack([model.predict(X_scaled) for model in models])
    # Nồng độ âm không có ý nghĩa đo lường nên chặn sau khi đổi đơn vị.
    return np.maximum(scaler_y.inverse_transform(scaled), 0)


def regression_path(root: Path, model: str, horizon: int, pollutant: str | None = None) -> Path:
    """Tạo đường dẫn model theo tên mô hình, mốc và chất nếu cần."""
    suffix = f"_{pollutant}" if pollutant is not None else ""
    return root / "models" / f"{model}_{horizon}h{suffix}.joblib"
