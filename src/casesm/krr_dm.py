"""
Kernel Ridge Regression wrapper for predicting density matrices
from QMLearn-style vext features.

Important:
    This model can predict either from precomputed X or directly from ASE Atoms.
    The direct Atoms path mirrors QMLearn:

        atoms -> refqmmol.duplicate(atoms) -> qmmol.vext -> KRR -> gamma

This avoids comparing precomputed test vext/gamma against a separately aligned
qmmol during energy evaluation.
"""

from __future__ import annotations

import numpy as np
from sklearn.kernel_ridge import KernelRidge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV


class DensityMatrixKRR:
    def __init__(
        self,
        kernel: str = "rbf",
        alpha: float = 1e-3,
        gamma: float | None = None,
        scale_features: bool = False,
        n_electrons: float | None = None,
        refqmmol=None,
    ):
        self.krr = KernelRidge(kernel=kernel, alpha=alpha, gamma=gamma)
        self.scaler = StandardScaler() if scale_features else None
        self.n_electrons = n_electrons
        self.refqmmol = refqmmol
        self.qmmol = None
        self._n_orb: int | None = None

    # ------------------------------------------------------------
    # Feature construction
    # ------------------------------------------------------------

    def set_refqmmol(self, refqmmol):
        self.refqmmol = refqmmol
        self._n_orb = refqmmol.engine.nao
        return self

    def atoms_to_vext(self, atoms) -> np.ndarray:
        """
        QMLearn-style feature construction.

        Parameters
        ----------
        atoms : ase.Atoms

        Returns
        -------
        X : ndarray, shape (1, n_features)
            Flattened vext from aligned duplicated QMMol.
        """
        if self.refqmmol is None:
            raise ValueError("refqmmol is required for atoms_to_vext().")

        self.qmmol = self.refqmmol.duplicate(atoms)
        return self.qmmol.vext.ravel()[None, :]

    def _prepare_X_fit(self, X):
        X = np.asarray([x.ravel() for x in X]) if not isinstance(X, np.ndarray) else X
        if X.ndim > 2:
            X = X.reshape(len(X), -1)
        return X

    def _prepare_X_predict(self, X):
        X = np.asarray(X)
        if X.ndim == 1:
            X = X[None, :]
        elif X.ndim > 2:
            X = X.reshape(len(X), -1)
        return X

    # ------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------

    def fit(self, X, dm) -> "DensityMatrixKRR":
        """
        Fit from precomputed vext/gamma arrays.

        X may be:
            list of vext matrices, shape [(nao, nao), ...]
            or ndarray, shape (n_samples, n_features)

        dm may be:
            list/array of gamma matrices, shape (n_samples, nao, nao)
        """
        X = self._prepare_X_fit(X)
        dm = np.asarray(dm)

        n_samples, n_orb, _ = dm.shape
        self._n_orb = n_orb
        y = dm.reshape(n_samples, -1)

        if self.scaler is not None:
            X = self.scaler.fit_transform(X)

        self.krr.fit(X, y)
        return self

    # ------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------

    def predict_from_X(self, X) -> np.ndarray:
        """
        Predict density matrices from precomputed features.
        """
        X = self._prepare_X_predict(X)

        if self.scaler is not None:
            X = self.scaler.transform(X)

        y_flat = self.krr.predict(X)

        if self._n_orb is None:
            raise ValueError("Model does not know n_orb. Fit first or set refqmmol.")

        n = len(X)
        dm_pred = y_flat.reshape(n, self._n_orb, self._n_orb)

        dm_pred = 0.5 * (dm_pred + dm_pred.transpose(0, 2, 1))

        if self.n_electrons is not None:
            traces = np.trace(dm_pred, axis1=1, axis2=2)[:, None, None]
            dm_pred = dm_pred * (self.n_electrons / traces)

        return dm_pred

    def predict(self, X_or_atoms) -> np.ndarray:
        """
        Backward-compatible prediction.

        If given ndarray/list features: predicts from X.
        If given ASE Atoms: builds vext through refqmmol.duplicate(atoms).
        """
        if hasattr(X_or_atoms, "get_positions"):
            X = self.atoms_to_vext(X_or_atoms)
            return self.predict_from_X(X)[0]

        return self.predict_from_X(X_or_atoms)

    def predict_with_qmmol(self, atoms):
        """
        QMLearn-style prediction.

        Returns
        -------
        gamma : ndarray, shape (nao, nao)
        qmmol : aligned duplicated QMMol
        """
        gamma = self.predict(atoms)
        return gamma, self.qmmol

    # ------------------------------------------------------------
    # Evaluation helpers
    # ------------------------------------------------------------

    def mae_frobenius(self, X, dm_true) -> float:
        dm_pred = self.predict_from_X(X)
        diff = dm_pred - dm_true
        return float(np.sqrt((diff**2).sum(axis=(1, 2))).mean())

    @classmethod
    def cross_validate(
        cls,
        X,
        dm,
        param_grid: dict | None = None,
        cv: int = 5,
        scale_features: bool = False,
        refqmmol=None,
    ) -> "DensityMatrixKRR":

        if param_grid is None:
            param_grid = {
                "alpha": np.logspace(-8, -2, 7),
                "gamma": np.logspace(-8, 1, 10),
            }

        X = np.asarray([x.ravel() for x in X]) if not isinstance(X, np.ndarray) else X
        if X.ndim > 2:
            X = X.reshape(len(X), -1)

        dm = np.asarray(dm)
        n_samples, n_orb, _ = dm.shape
        y = dm.reshape(n_samples, -1)

        if scale_features:
            scaler = StandardScaler()
            X_fit = scaler.fit_transform(X)
        else:
            scaler = None
            X_fit = X

        gs = GridSearchCV(
            KernelRidge(kernel="rbf"),
            param_grid,
            cv=cv,
            scoring="neg_mean_squared_error",
            n_jobs=-1,
        )
        gs.fit(X_fit, y)

        best = gs.best_params_
        print(f"Best params: alpha={best['alpha']:.2e}, gamma={best['gamma']:.2e}")

        model = cls(
            kernel="rbf",
            alpha=best["alpha"],
            gamma=best["gamma"],
            scale_features=scale_features,
            refqmmol=refqmmol,
        )
        model.scaler = scaler
        model.krr = gs.best_estimator_
        model._n_orb = n_orb
        return model