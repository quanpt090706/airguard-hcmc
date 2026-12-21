"""Cây quyết định và Random Forest, đa nhiệm và đơn nhiệm. Phụ trách: thành viên 2."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.tree import DecisionTreeRegressor


def fit_tree_multi(X_train: pd.DataFrame, Y_train: pd.DataFrame) -> DecisionTreeRegressor:
    """Huấn luyện một cây quyết định dự báo cùng lúc ba chất.

    Vào: đặc trưng và nhãn ba chất của Train đã chuẩn hóa. Ra: cây đã fit.
    Dùng cùng mẫu với Random Forest đa nhiệm.
    """
    raise NotImplementedError


def fit_rf_multi(X_train: pd.DataFrame, Y_train: pd.DataFrame) -> RandomForestRegressor:
    """Huấn luyện Random Forest đa nhiệm, model chính của đồ án.

    Vào: đặc trưng và nhãn ba chất của Train. Ra: rừng đã fit, mỗi mốc một model.
    """
    raise NotImplementedError


def fit_rf_single(
    X_train: pd.DataFrame, y_train: pd.Series, pollutant: str
) -> RandomForestRegressor:
    """Huấn luyện Random Forest riêng cho một chất, để so sánh với đa nhiệm.

    Vào: đặc trưng, nhãn một chất và tên chất. Ra: rừng đã fit trên cùng mẫu với bản đa nhiệm.
    """
    raise NotImplementedError
