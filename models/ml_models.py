"""
Energy Load Forecasting — Machine Learning Models
==================================================
Implements LightGBM model for energy forecasting.
"""

import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

# Ensure project root is on path for config import
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

log = logging.getLogger(__name__)


class LightGBMModel:
    """
    LightGBM Regressor for energy forecasting.

    Handles high-dimensional features (especially macroeconomic FRED data)
    with built-in regularization to prevent overfitting.
    """

    def __init__(self,
                 n_estimators: int = 1000,
                 learning_rate: float = 0.05,
                 num_leaves: int = 31,
                 max_depth: int = -1,
                 min_child_samples: int = 20,
                 subsample: float = 0.8,
                 colsample_bytree: float = 0.8,
                 reg_alpha: float = 0.0,
                 reg_lambda: float = 0.0,
                 random_state: int = 42,
                 n_jobs: int = -1):
        """
        Initialize LightGBM model.

        Parameters
        ----------
        n_estimators : int
            Number of boosting rounds
        learning_rate : float
            Boosting learning rate
        num_leaves : int
            Maximum number of leaves in one tree
        max_depth : int
            Maximum tree depth (-1 means no limit)
        min_child_samples : int
            Minimum number of data needed in a child
        subsample : float
            Subsample ratio of the training instances
        colsample_bytree : float
            Subsample ratio of columns when constructing each tree
        reg_alpha : float
            L1 regularization term on weights
        reg_lambda : float
            L2 regularization term on weights
        random_state : int
            Random seed for reproducibility
        n_jobs : int
            Number of parallel threads (-1 means use all)
        """
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.max_depth = max_depth
        self.min_child_samples = min_child_samples
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.random_state = random_state
        self.n_jobs = n_jobs

        self.model = None
        self.feature_names = None
        self._evals_result = {}

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series,
            X_valid: pd.DataFrame = None, y_valid: pd.Series = None,
            early_stopping_rounds: int = 50, verbose: int = 50):
        """
        Fit the LightGBM model.

        Parameters
        ----------
        X_train : pd.DataFrame
            Training features
        y_train : pd.Series
            Training target
        X_valid : pd.DataFrame, optional
            Validation features for early stopping
        y_valid : pd.Series, optional
            Validation target for early stopping
        early_stopping_rounds : int
            Early stopping rounds
        verbose : int
            Verbosity for training output
        """
        self.feature_names = list(X_train.columns)

        # Create LightGBM datasets
        train_data = lgb.Dataset(X_train, label=y_train, feature_name=self.feature_names)

        valid_sets = [train_data]
        valid_names = ['train']

        if X_valid is not None and y_valid is not None:
            valid_data = lgb.Dataset(X_valid, label=y_valid,
                                   feature_name=self.feature_names, reference=train_data)
            valid_sets.append(valid_data)
            valid_names.append('valid')

        # LightGBM parameters
        params = {
            'objective': 'regression',
            'metric': ['l1', 'l2', 'rmse'],
            'boosting_type': 'gbdt',
            'n_estimators': self.n_estimators,
            'learning_rate': self.learning_rate,
            'num_leaves': self.num_leaves,
            'max_depth': self.max_depth,
            'min_child_samples': self.min_child_samples,
            'subsample': self.subsample,
            'colsample_bytree': self.colsample_bytree,
            'reg_alpha': self.reg_alpha,
            'reg_lambda': self.reg_lambda,
            'random_state': self.random_state,
            'n_jobs': self.n_jobs,
            'verbose': -1,  # Disable LightGBM's own verbose output
            'verbosity': -1
        }

        log.info(f"Training LightGBM with {len(self.feature_names)} features...")
        log.info(f"Parameters: n_estimators={self.n_estimators}, "
                f"learning_rate={self.learning_rate}, num_leaves={self.num_leaves}")

        callbacks = []
        if X_valid is not None and early_stopping_rounds:
            callbacks.append(lgb.early_stopping(stopping_rounds=early_stopping_rounds))
        if verbose > 0:
            callbacks.append(lgb.log_evaluation(period=verbose))

        # Train model
        self.model = lgb.train(
            params,
            train_data,
            valid_sets=valid_sets,
            valid_names=valid_names,
            callbacks=callbacks
        )

        log.info(f"LightGBM training completed. Best iteration: {self.model.best_iteration}")

        return self

    def predict(self, X_test: pd.DataFrame) -> np.ndarray:
        """
        Predict using the fitted model.

        Parameters
        ----------
        X_test : pd.DataFrame
            Test features

        Returns
        -------
        np.ndarray
            Predicted values
        """
        if self.model is None:
            raise ValueError("Model not fitted yet. Call fit() first.")

        # Ensure feature order matches training
        if list(X_test.columns) != self.feature_names:
            log.warning("Feature order mismatch. Reordering to match training.")
            X_test = X_test[self.feature_names]

        return self.model.predict(X_test, num_iteration=self.model.best_iteration)

    def get_feature_importance(self, importance_type: str = 'gain') -> pd.DataFrame:
        """
        Return feature importance.

        Parameters
        ----------
        importance_type : str
            Type of importance ('split', 'gain', etc.)

        Returns
        -------
        pd.DataFrame
            Feature importance DataFrame
        """
        if self.model is None:
            raise ValueError("Model not fitted yet.")

        importance = self.model.feature_importance(importance_type=importance_type)

        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)

        return importance_df

    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
        """
        Evaluate model performance.

        Parameters
        ----------
        X_test : pd.DataFrame
            Test features
        y_test : pd.Series
            Test target

        Returns
        -------
        dict
            Dictionary with evaluation metrics
        """
        y_pred = self.predict(X_test)

        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)

        return {
            'mae': mae,
            'mse': mse,
            'rmse': rmse,
            'r2': r2,
            'predictions': y_pred
        }