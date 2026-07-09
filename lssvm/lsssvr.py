from numbers import Real
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.utils import check_X_y
from sklearn.exceptions import NotFittedError
from scipy.sparse.linalg import lsmr


class LSSVR(BaseEstimator, RegressorMixin):
    """
Least Squares Support Vector Regression (LSSVR).

This class implements an LS-SVR-style regression model following the
scikit-learn estimator interface by inheriting from BaseEstimator and
RegressorMixin.

Parameters
----------
kernel : {'linear', 'poly', 'rbf'} or callable, default='rbf'
    Kernel type used by the model. It must be one of 'linear', 'poly',
    'rbf', or a callable custom kernel.

gamma : float, default=1.0
    Regularization parameter of LS-SVR. Larger values reduce the effect
    of regularization and force the model to fit the training data more
    closely, while smaller values increase regularization.

sigma : {'scale', 'auto'} or float, default='scale'
    Width parameter of the RBF kernel. Used only when `kernel='rbf'`.

    - If `sigma='scale'`, sigma is computed from the data variance.
    - If `sigma='auto'`, sigma is computed from the number of features.
    - If a float is given, it is used directly as the RBF kernel width.

degree : int, default=3
    Degree of the polynomial kernel. Used only when `kernel='poly'`.

coef0 : float, default=0.0
    Independent term in the polynomial kernel. Used only when
    `kernel='poly'`.

epsilon : float, default=0.1
    Width of the epsilon-insensitive zone applied to the regression
    targets and predictions.

Attributes
----------
support_ : ndarray of shape (n_samples,)
    Boolean mask indicating the selected support samples.

support_vectors_ : ndarray of shape (n_support, n_features)
    Training samples used by the model.

alpha_ : ndarray of shape (n_support, 1)
    Dual coefficients used in the regression function.

bias_ : float
    Bias term of the regression function.

K_ : ndarray of shape (n_support, n_support)
    Kernel matrix computed on the support vectors.

_sigma : float
    Effective numeric value of `sigma` used internally for the RBF kernel.

_gamma_rbf : float
    Effective RBF kernel coefficient computed from `sigma` as
    1 / (2 * sigma^2). Used only when `kernel='rbf'`.
"""
    def __init__(
        self,
        kernel="rbf",
        gamma=1.0,          # regularization parameter
        sigma="scale",      # RBF kernel width
        degree=3,
        coef0=0.0,
        epsilon=0.1
    ):
        assert kernel in ['linear', 'rbf', 'poly'] or callable(kernel), "Invalid kernel"
        assert isinstance(gamma, Real) and gamma > 0, "gamma must be a positive float"
        assert isinstance(sigma, Real) or sigma in ["scale", "auto"], \
            "sigma must be a positive float or 'scale' or 'auto'"
        if isinstance(sigma, Real):
            assert sigma > 0, "sigma must be positive"
        assert isinstance(epsilon, Real) and epsilon >= 0, "epsilon must be non-negative"

        self.kernel = kernel
        self.gamma = gamma      # only regularization
        self.sigma = sigma      # only RBF width
        self.degree = degree
        self.coef0 = coef0
        self.epsilon = epsilon

    def fit(self, X, y, support=None):
        X, y = check_X_y(X, y, multi_output=False, dtype='float')

        # resolve sigma only for RBF kernel
        if self.kernel == 'rbf':
            if isinstance(self.sigma, str):
                if self.sigma == "scale":
                    X_var = X.var()
                    gamma_rbf = 1.0 / (X.shape[1] * X_var) if X_var != 0 else 1.0
                    self._sigma = np.sqrt(1.0 / (2.0 * gamma_rbf))
                elif self.sigma == "auto":
                    gamma_rbf = 1.0 / X.shape[1]
                    self._sigma = np.sqrt(1.0 / (2.0 * gamma_rbf))
            else:
                self._sigma = self.sigma

            self._gamma_rbf = 1.0 / (2.0 * self._sigma ** 2)

        self.support_ = np.ones(X.shape[0], dtype=bool) if support is None else support
        self.support_vectors_ = X[self.support_, :]
        support_labels = y[self.support_].reshape(-1, 1)

        self.K_ = self.kernel_func(self.support_vectors_, self.support_vectors_)
        n = support_labels.shape[0]

        omega = self.K_.copy()

        ones = np.ones((n, 1))
        A = np.block([
            [np.array([[0.]]), ones.T],
            [ones, omega + (1 / self.gamma) * np.eye(n)]
        ])

        B = np.zeros((n + 1, 1))
        B[0] = 0

        # epsilon-insensitive variant
        signed_target = np.sign(support_labels) * np.maximum(np.abs(support_labels) - self.epsilon, 0)
        B[1:] = signed_target

        try:
            z = lsmr(A, B.ravel())[0]
        except Exception:
            z = (np.linalg.pinv(A) @ B).ravel()

        self.bias_ = z[0]
        self.alpha_ = z[1:].reshape(-1, 1)

        return self

    def predict(self, X):
        if not hasattr(self, 'support_vectors_'):
            raise NotFittedError("This LSSVR instance is not fitted yet.")

        if X.ndim == 1:
            X = X.reshape(1, -1)

        K = self.kernel_func(self.support_vectors_, X)
        predictions = (K.T @ self.alpha_).ravel() + self.bias_

        return np.where(np.abs(predictions) < self.epsilon, 0, predictions)

    def kernel_func(self, u, v):
        if self.kernel == 'linear':
            return np.dot(u, v.T)

        elif self.kernel == 'rbf':
            return rbf_kernel(u, v, gamma=self._gamma_rbf)

        elif self.kernel == 'poly':
            return (np.dot(u, v.T) + self.coef0) ** self.degree

        elif callable(self.kernel):
            return self.kernel(u, v)

        else:
            return np.dot(u, v.T)

    def norm_weights(self):
        A = self.alpha_ @ self.alpha_.T
        W = A * self.K_
        return np.sqrt(np.sum(np.diag(W)))