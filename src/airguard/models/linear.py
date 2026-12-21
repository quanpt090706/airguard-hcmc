"""Ridge, Lasso và SVR. Phụ trách: thành viên 3."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from sklearn.linear_model import Lasso, Ridge
    from sklearn.svm import SVR


def fit_ridge(
    X_train: pd.DataFrame,
    Y_train: pd.DataFrame,
    X_val: pd.DataFrame,
    Y_val: pd.DataFrame,
    alphas: list[float],
) -> Ridge:
    """Huấn luyện Ridge (L2), chọn hệ số điều chuẩn trên Validation.

    Vào: đặc trưng và nhãn của Train, Validation, danh sách alpha. Ra: model với alpha tốt nhất. Test không dùng để chọn.
    """
    raise NotImplementedError


def fit_lasso(
    X_train: pd.DataFrame,
    Y_train: pd.DataFrame,
    X_val: pd.DataFrame,
    Y_val: pd.DataFrame,
    alphas: list[float],
) -> Lasso:
    """Huấn luyện Lasso (L1), chọn hệ số điều chuẩn trên Validation.

    Vào: đặc trưng và nhãn của Train, Validation, danh sách alpha. Ra: model với alpha tốt nhất.
    """
    raise NotImplementedError


def fit_svr(X_train: pd.DataFrame, y_train: pd.Series) -> SVR:
    """Huấn luyện SVR (hồi quy vector hỗ trợ) cho một chất, dùng đặc trưng đã chuẩn hóa.

    Vào: đặc trưng đã chuẩn hóa và nhãn một chất của Train. Ra: model đã fit trên cùng mẫu.
    """
    raise NotImplementedError
