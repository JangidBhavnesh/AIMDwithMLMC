"""
Kernel Ridge Regression wrapper for predicting density matrices.

Follows the QMLearn model pattern: fit on feature vectors, predict
the flattened DM, reshape and symmetrize on output.
"""
from __future__ import annotations

import numpy as np
from sklearn.kernel_ridge import KernelRidge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV


class DensityMatrixKRR:
    """KRR model that predicts a symmetric (n_orb × n_orb) density matrix.

    Internally stores a single KernelRidge that maps feature vectors
    (n_features,) → flattened DM (n_orb²,).  On predict, the output
    is reshaped and symmetrized.

    Parameters
    ----------
    kernel : str
        Kernel name passed to KernelRidge (default 'rbf').
    alpha : float
        Regularization strength.
    gamma : float | None
        RBF / Laplacian kernel width.  None = sklearn default (1/n_features).
    scale_features : bool
        If True, standard-scale the input features before fitting.
    n_electrons : float | None
        If given, the predicted DM is trace-normalized so that
        Tr(DM) == n_electrons after prediction.
    """

    def __init__(
        self,
        kernel: str = "rbf",
        alpha: float = 1e-3,
        gamma: float | None = None,
        scale_features: bool = True,
        n_electrons: float | None = None,
    ):
        self.krr = KernelRidge(kernel=kernel, alpha=alpha, gamma=gamma)
        self.scaler = StandardScaler() if scale_features else None
        self.n_electrons = n_electrons
        self._n_orb: int | None = None

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray, dm_lo: np.ndarray) -> "DensityMatrixKRR":
        """Fit the KRR model.

        Parameters
        ----------
        X : ndarray (n_samples, n_features)
            Feature matrix (e.g. Coulomb matrix, vext).
        dm_lo : ndarray (n_samples, n_orb, n_orb)
            Target density matrices in the LO basis.

        Returns
        -------
        self
        """
        n_samples, n_orb, _ = dm_lo.shape
        self._n_orb = n_orb
        y = dm_lo.reshape(n_samples, -1)

        if self.scaler is not None:
            X = self.scaler.fit_transform(X)

        self.krr.fit(X, y)
        return self

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict density matrices.

        Parameters
        ----------
        X : ndarray (n_samples, n_features)

        Returns
        -------
        ndarray (n_samples, n_orb, n_orb), symmetrized.
        """
        if self.scaler is not None:
            X = self.scaler.transform(X)

        y_flat = self.krr.predict(X)
        n = len(X)
        dm_pred = y_flat.reshape(n, self._n_orb, self._n_orb)

        # symmetrize
        dm_pred = 0.5 * (dm_pred + dm_pred.transpose(0, 2, 1))

        # optional electron-count normalization
        if self.n_electrons is not None:
            traces = np.trace(dm_pred, axis1=1, axis2=2)[:, None, None]
            dm_pred = dm_pred * (self.n_electrons / traces)

        return dm_pred

    # ------------------------------------------------------------------
    # Evaluation helpers
    # ------------------------------------------------------------------

    def mae_per_element(self, X: np.ndarray, dm_true: np.ndarray) -> np.ndarray:
        """Return per-element MAE matrix (n_orb, n_orb)."""
        dm_pred = self.predict(X)
        return np.abs(dm_pred - dm_true).mean(axis=0)

    def mae_frobenius(self, X: np.ndarray, dm_true: np.ndarray) -> float:
        """Mean Frobenius distance between predicted and true DMs."""
        dm_pred = self.predict(X)
        diff = dm_pred - dm_true
        return float(np.sqrt((diff**2).sum(axis=(1, 2))).mean())

    # ------------------------------------------------------------------
    # Hyperparameter search
    # ------------------------------------------------------------------

    @classmethod
    def cross_validate(
        cls,
        X: np.ndarray,
        dm_lo: np.ndarray,
        param_grid: dict | None = None,
        cv: int = 5,
        scale_features: bool = True,
    ) -> "DensityMatrixKRR":
        """Grid-search over alpha/gamma and return the best fitted model.

        Parameters
        ----------
        X : ndarray (n_samples, n_features)
        dm_lo : ndarray (n_samples, n_orb, n_orb)
        param_grid : dict | None
            Passed to GridSearchCV.  Default: alpha in logspace(-6, 0),
            gamma in logspace(-3, 1).
        cv : int
            Number of cross-validation folds.

        Returns
        -------
        Best-fitted DensityMatrixKRR.
        """
        if param_grid is None:
            param_grid = {
                "alpha": np.logspace(-6, 0, 7),
                "gamma": np.logspace(-3, 1, 5),
            }

        n_samples, n_orb, _ = dm_lo.shape
        y = dm_lo.reshape(n_samples, -1)

        if scale_features:
            scaler = StandardScaler()
            X_fit = scaler.fit_transform(X)
        else:
            X_fit = X
            scaler = None

        gs = GridSearchCV(KernelRidge(kernel="rbf"), param_grid, cv=cv, scoring="neg_mean_squared_error")
        gs.fit(X_fit, y)

        best = gs.best_params_
        print(f"Best params: alpha={best['alpha']:.2e}, gamma={best['gamma']:.2e}")

        model = cls(
            kernel="rbf",
            alpha=best["alpha"],
            gamma=best["gamma"],
            scale_features=scale_features,
        )
        model.scaler = scaler
        model.krr = gs.best_estimator_
        model._n_orb = n_orb
        return model
