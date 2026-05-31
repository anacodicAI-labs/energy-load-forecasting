"""
Energy Load Forecasting — Classical Models
============================================
Tier 1: Linear Regression, Exponential Smoothing (Holt-Winters), SARIMA
"""

import logging
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# 1. Linear Regression (+ Ridge, Lasso)
# ═══════════════════════════════════════════════════════════════════════════════

class LinearRegressionModel:
    """
    Multivariate Linear Regression for energy forecasting.

    Uses macroeconomic + weather features to predict energy load.
    Supports: OLS, Ridge (L2), Lasso (L1).
    """

    def __init__(self, variant: str = "ridge", alpha: float = 1.0):
        self.variant = variant
        self.alpha = alpha
        self.scaler = StandardScaler()
        self.model = None
        self.feature_names = None

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series):
        """Fit the linear model."""
        self.feature_names = list(X_train.columns)

        X_scaled = self.scaler.fit_transform(X_train)

        if self.variant == "ols":
            self.model = LinearRegression()
        elif self.variant == "ridge":
            self.model = Ridge(alpha=self.alpha)
        elif self.variant == "lasso":
            self.model = Lasso(alpha=self.alpha, max_iter=10000)
        else:
            raise ValueError(f"Unknown variant: {self.variant}")

        self.model.fit(X_scaled, y_train)

        log.info(
            f"LinearRegression({self.variant}) fitted with "
            f"{X_train.shape[1]} features, α={self.alpha}"
        )

        return self

    def predict(self, X_test: pd.DataFrame) -> np.ndarray:
        """Predict using the fitted model."""
        X_scaled = self.scaler.transform(X_test)
        return self.model.predict(X_scaled)

    def get_feature_importance(self) -> pd.DataFrame:
        """Return feature importance (absolute coefficient values)."""
        if self.model is None:
            raise ValueError("Model not fitted yet.")

        importance = pd.DataFrame({
            "feature": self.feature_names,
            "coefficient": self.model.coef_,
            "abs_coefficient": np.abs(self.model.coef_),
        }).sort_values("abs_coefficient", ascending=False)

        return importance


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Exponential Smoothing (Holt-Winters)
# ═══════════════════════════════════════════════════════════════════════════════

class ExponentialSmoothingModel:
    """
    Holt-Winters Triple Exponential Smoothing.

    Captures: Level + Trend + Seasonality
    Best for: univariate time series with seasonal patterns.
    """

    def __init__(
        self,
        seasonal_periods: int = 12,
        trend: str = "add",
        seasonal: str = "add",
        damped_trend: bool = True,
    ):
        self.seasonal_periods = seasonal_periods
        self.trend = trend
        self.seasonal = seasonal
        self.damped_trend = damped_trend
        self.model = None
        self.fitted = None

    def fit(self, y_train: pd.Series):
        """Fit the Holt-Winters model."""
        from statsmodels.tsa.holtwinters import ExponentialSmoothing

        self.model = ExponentialSmoothing(
            y_train,
            trend=self.trend,
            seasonal=self.seasonal,
            seasonal_periods=self.seasonal_periods,
            damped_trend=self.damped_trend,
        )
        self.fitted = self.model.fit(optimized=True)

        log.info(
            f"Holt-Winters fitted: trend={self.trend}, "
            f"seasonal={self.seasonal}, period={self.seasonal_periods}"
        )
        log.info(
            f"  Smoothing params: α={self.fitted.params['smoothing_level']:.3f}, "
            f"β={self.fitted.params['smoothing_trend']:.3f}, "
            f"γ={self.fitted.params['smoothing_seasonal']:.3f}"
        )

        return self

    def predict(self, steps: int) -> np.ndarray:
        """Forecast `steps` periods ahead."""
        if self.fitted is None:
            raise ValueError("Model not fitted yet.")
        return self.fitted.forecast(steps).values


# ═══════════════════════════════════════════════════════════════════════════════
# 3. SARIMA (Seasonal ARIMA)
# ═══════════════════════════════════════════════════════════════════════════════

class SARIMAModel:
    """
    Seasonal ARIMA model.

    Parameters (p,d,q)(P,D,Q,s) are either user-specified or auto-selected.
    """

    def __init__(
        self,
        order: tuple = (1, 1, 1),
        seasonal_order: tuple = (1, 1, 1, 12),
        auto_select: bool = False,
    ):
        self.order = order
        self.seasonal_order = seasonal_order
        self.auto_select = auto_select
        self.model = None
        self.fitted = None

    def fit(self, y_train: pd.Series):
        """Fit the SARIMA model."""
        if self.auto_select:
            self._auto_fit(y_train)
        else:
            self._manual_fit(y_train)

        return self

    def _manual_fit(self, y_train):
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        self.model = SARIMAX(
            y_train,
            order=self.order,
            seasonal_order=self.seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        self.fitted = self.model.fit(disp=False)

        log.info(
            f"SARIMA{self.order}x{self.seasonal_order} fitted. "
            f"AIC={self.fitted.aic:.2f}"
        )

    def _auto_fit(self, y_train):
        """Grid search for best SARIMA parameters."""
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        import itertools

        p = d = q = range(0, 3)
        seasonal_s = self.seasonal_order[3]

        best_aic = np.inf
        best_order = None
        best_seasonal = None

        log.info("Auto-selecting SARIMA parameters (this may take a while)...")

        for order in itertools.product(p, d, q):
            for seasonal in itertools.product(range(0, 2), range(0, 2), range(0, 2)):
                seasonal_order = (*seasonal, seasonal_s)
                try:
                    model = SARIMAX(
                        y_train,
                        order=order,
                        seasonal_order=seasonal_order,
                        enforce_stationarity=False,
                        enforce_invertibility=False,
                    )
                    result = model.fit(disp=False, maxiter=50)
                    if result.aic < best_aic:
                        best_aic = result.aic
                        best_order = order
                        best_seasonal = seasonal_order
                except Exception:
                    continue

        log.info(
            f"Best SARIMA: {best_order}x{best_seasonal}, AIC={best_aic:.2f}"
        )

        self.order = best_order
        self.seasonal_order = best_seasonal
        self._manual_fit(y_train)

    def predict(self, steps: int) -> np.ndarray:
        """Forecast `steps` periods ahead."""
        if self.fitted is None:
            raise ValueError("Model not fitted yet.")
        forecast = self.fitted.forecast(steps=steps)
        return forecast.values
