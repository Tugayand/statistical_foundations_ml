# from numbers import Real

# import numpy as np
# from sklearn.base import BaseEstimator, ClassifierMixin
# from sklearn.metrics.pairwise import rbf_kernel
# from sklearn.utils import check_X_y
# from sklearn.exceptions import NotFittedError
# from scipy.sparse.linalg import lsmr

# class LSSVC(BaseEstimator, ClassifierMixin):
#     """
#         Least Squares Support Vector Classification (LSSVC) class.

#         This class implements the LSSVC algorithm for regression. It inherits from sklearn's BaseEstimator and RegressorMixin.

#         Parameters
#         ----------
#         kernel : str or callable, default="rbf"
#             Specifies the kernel type to be used in the algorithm.
#             It must be one of 'linear', 'poly', 'rbf' or a callable.
#             If none is given, 'rbf' will be used.

#         degree : int, default=3
#             Degree of the polynomial kernel function ('poly').
#             Ignored by all other kernels.

#         gamma : {'scale', 'auto'} or float, default="scale"
#             In Scikit learn convention, is the kernel coefficient for 'rbf', 'poly'
#             In LS-SVM convention, is the regularization parameter.

#         sigma : {'scale', 'auto'} or float, default=None
#             Kernel coefficient for 'rbf', 'poly'
#             Used only when convention is LS-SVM.

#         coef0 : float, default=0.0
#             Independent term in kernel function.
#             It is only significant in 'poly' and 'sigmoid'.

#         C : float, default=None
#             Regularization parameter. The strength of the regularization is inversely proportional to C.
#             Used only when convention is Scikit learn.

#         Attributes
#         ----------
#         support_ : ndarray of shape (n_samples,)
#             Indices of support vectors.

#         support_vectors_ : ndarray of shape (n_samples, n_features)
#             Support vectors.

#         alpha_ : ndarray of shape (n_samples,)
#             Coefficients of the support vector in the decision function.

#         bias_ : float
#             Bias term in decision function.

#         K_ : ndarray of shape (n_samples, n_samples)
#             Precomputed kernel matrix.

#         _gamma : float
#             Computed gamma value based on input gamma parameter and data variance.

#         """

#     def __init__(self,
#                  kernel="rbf",
#                  degree=3,
#                  gamma="scale",
#                  sigma=None,
#                  coef0=0.0,
#                  C=None
#                  ):

#         assert kernel in ['linear', 'rbf', 'poly'] or callable(kernel), "Invalid kernel"

#         if C is None and sigma is None:
#             C = 1.0

#         self.convention_skit = C is not None
#         if self.convention_skit:
#             assert isinstance(gamma, Real) or gamma in ['scale', 'auto'], "gamma must be a float or 'scale' or 'auto'"
#             self.C = C
#             self.gamma = gamma

#         else:
#             assert isinstance(sigma, Real) or sigma in ['scale', 'auto'], "sigma must be a float or 'scale' or 'auto'"
#             assert isinstance(gamma, Real), "In LS-SVM convention, gamma must be a float"
#             self.C = gamma
#             self.gamma = sigma if isinstance(sigma, str) else 1/(2*sigma**2)

#         self.sigma = np.sqrt(1/(2*self.gamma)) if not(isinstance(self.gamma, str)) else self.gamma
#         self.kernel = kernel
#         self.degree = degree
#         self.coef0 = coef0

#     def fit(self, X, y, support=None):
#         """Fit the model according to the given training data.
#         Parameters
#         ----------
#         X : {array-like, sparse matrix} of shape (n_samples, n_features)
#             Training data

#         y : array-like of shape (n_samples,) or (n_samples, n_targets)
#             Target values.

#         support : boolean np.array of shape (n_samples,), default = None
#             Array for support vector selection.

#         Returns
#         -------
#         self : object
#             An instance of the estimator.
#         """
#         X, y = check_X_y(X, y, dtype='float')

#         self.y_labels = np.unique(y)

#         assert len(self.y_labels) > 1, "The target variable must have at least two classes"

#         if isinstance(self.gamma, str):
#             if self.gamma == "scale":
#                 X_var = X.var()
#                 self._gamma = 1.0 / (X.shape[1] * X_var) if X_var != 0 else 1.0
#             elif self.gamma == "auto":
#                 self._gamma = 1.0 / X.shape[1]
#         elif isinstance(self.gamma, Real):
#             self._gamma = self.gamma

#         self.support_ = np.ones(X.shape[0], dtype=bool)
#         self.support_vectors_ = X[self.support_, :]
#         self.support_labels = y[self.support_]

#         self.K_ = self.kernel_func(X, self.support_vectors_) # cache kernel matrix



#         if len(self.y_labels) > 2: # multiclass classification, one-vs-all approach
#             n_classes = len(self.y_labels)
#             self.bias_ = np.zeros(n_classes)
#             self.alpha_ = np.zeros((n_classes, len(y)))

#             for i in range(n_classes):
#                 # converting to +1 for the desired class and -1 for all
#                 # other classes
#                 y_values = np.where(y == self.y_labels[i], +1, -1)[:,np.newaxis]

#                 self.bias_[i], self.alpha_[i] = self._optimize_parameters(y_values)
#         else:
#             y_values = np.where(y == self.y_labels[0], +1, -1)[:,np.newaxis]

#             self.bias_,self.alpha_ = self._optimize_parameters(y_values)

#         return self

#     def _optimize_parameters(self,y):
#         y = y[self.support_]

#         omega = np.multiply(y*y.T,self.K_)
#         np.fill_diagonal(omega, omega.diagonal() + self.support_ / self.C)

#         A = np.block([
#             [0, y.T],
#             [y, omega + self.support_ / self.C * np.eye(self.support_labels.shape[0])]
#         ])
#         shape = np.array(self.support_labels.shape)
#         shape[0] += 1
#         B = np.ones(shape)
#         B[0] = 0
#         try:
#             z = lsmr(A.T, B)[0]
#         except:
#             z = np.linalg.pinv(A).T @ B
#         bias = z[0]
#         alpha = z[1:]
#         alpha = alpha[self.support_]

#         return bias, alpha

#     def predict(self, X):
#         """
#         Predict using the estimator.
#         Parameters
#         ----------
#         X : array-like or sparse matrix, shape (n_samples, n_features)
#             Samples.

#         Returns
#         -------
#         y : array-like of shape (n_samples,) or (n_samples, n_targets)
#             Returns predicted values.
#         """

#         if not hasattr(self, 'support_vectors_'):
#             raise NotFittedError
#         assert len(self.y_labels) > 1, "Error with number of classes cannot be 1, may need retraining"

#         K = self.kernel_func(self.support_vectors_, X)
#         if len(self.y_labels) > 2:  # multiclass classification, one-vs-all approach
#             n_classes = len(self.y_labels)

#             y = np.zeros((X.shape[0], n_classes))

#             for i in range(n_classes):
#                 # converting to +1 for the desired class and -1 for all other classes
#                 y_values = np.where(self.support_labels == self.y_labels[i], +1, -1)
#                 s = np.multiply(self.alpha_[i], y_values)
#                 y[:,i] = np.dot(s, K) + self.bias_[i]
#             predictions = np.argmax(y, axis=1)
#             y_pred_labels = np.array([self.y_labels[i] for i in predictions])
#         else:
#             y_values = np.where(self.support_labels == self.y_labels[0], +1, -1)

#             y = np.sign(np.dot(np.multiply(self.alpha_, y_values), K) + self.bias_)
#             y_pred_labels = np.where(y == -1, self.y_labels[1], self.y_labels[0])

#         return y_pred_labels

#     def kernel_func(self, u, v):
#         if self.kernel == 'linear':
#             return np.dot(u, v.T)

#         elif self.kernel == 'rbf':
#             return rbf_kernel(u, v, gamma=self._gamma)

#         elif self.kernel == 'poly':
#             return (self._gamma*np.dot(u, v.T) + self.coef0) ** self.degree

#         elif callable(self.kernel):
#             if hasattr(self.kernel, 'gamma'):
#                 return self.kernel(u, v, gamma=self._gamma)
#             else:
#                 return self.kernel(u, v)
#         else:
#             # default to linear
#             return np.dot(u, v.T)

#     def norm_weights(self):
#         A = self.alpha_.reshape(-1, 1) @ self.alpha_.reshape(-1, 1).T

#         W = A @ self.K_[self.support_, :]
#         return np.sqrt(np.sum(np.diag(W)))



from numbers import Real

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.utils import check_X_y
from sklearn.exceptions import NotFittedError
from scipy.sparse.linalg import lsmr


class LSSVC(BaseEstimator, ClassifierMixin):
    """
        Least Squares Support Vector Classification (LSSVC).

        This class implements the LS-SVC algorithm for classification and follows
        the scikit-learn estimator interface by inheriting from BaseEstimator and
        ClassifierMixin.

        Parameters
        ----------
        kernel : {'linear', 'poly', 'rbf'} or callable, default='rbf'
            Kernel type used by the model. It must be one of 'linear', 'poly',
            'rbf', or a callable custom kernel.

        gamma : float, default=1.0
            Regularization parameter of LS-SVM. Larger values reduce the effect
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

        Attributes
        ----------
        support_ : ndarray of shape (n_samples,)
            Boolean mask indicating the selected support samples.

        support_vectors_ : ndarray of shape (n_support, n_features)
            Training samples used by the model.

        support_labels : ndarray of shape (n_support,)
            Class labels corresponding to the support vectors.

        alpha_ : ndarray of shape (n_support,) or (n_classes, n_support)
            Dual coefficients used in the decision function.

        bias_ : float or ndarray of shape (n_classes,)
            Bias term(s) of the decision function.

        K_ : ndarray of shape (n_support, n_support)
            Kernel matrix computed on the support vectors.

        _sigma : float
            Effective numeric value of `sigma` used internally for the RBF kernel.

        _gamma_rbf : float
            Effective RBF kernel coefficient computed from `sigma` as
            1 / (2 * sigma^2). Used only when `kernel='rbf'`.

        y_labels : ndarray of shape (n_classes,)
            Unique class labels found in the training set.
"""
    def __init__(
        self,
        kernel="rbf",
        gamma=1.0,          # regularization parameter
        sigma="scale",      # RBF kernel width
        degree=3,
        coef0=0.0
    ):
        assert kernel in ['linear', 'rbf', 'poly'] or callable(kernel), "Invalid kernel"
        assert isinstance(gamma, Real) and gamma > 0, "gamma must be a positive float"
        assert isinstance(sigma, Real) or sigma in ["scale", "auto"], \
            "sigma must be a positive float or 'scale' or 'auto'"

        if isinstance(sigma, Real):
            assert sigma > 0, "sigma must be positive"

        self.kernel = kernel
        self.gamma = gamma      # only regularization
        self.sigma = sigma      # only RBF width
        self.degree = degree
        self.coef0 = coef0

    def fit(self, X, y, support=None):
        X, y = check_X_y(X, y, dtype='float')

        self.y_labels = np.unique(y)
        assert len(self.y_labels) > 1, "The target variable must have at least two classes"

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
        self.support_labels = y[self.support_]

        self.K_ = self.kernel_func(self.support_vectors_, self.support_vectors_)

        if len(self.y_labels) > 2:
            n_classes = len(self.y_labels)
            self.bias_ = np.zeros(n_classes)
            self.alpha_ = np.zeros((n_classes, self.support_.sum()))

            for i in range(n_classes):
                y_values = np.where(y[self.support_] == self.y_labels[i], +1, -1)[:, np.newaxis]
                self.bias_[i], self.alpha_[i] = self._optimize_parameters(y_values)
        else:
            y_values = np.where(y[self.support_] == self.y_labels[0], +1, -1)[:, np.newaxis]
            self.bias_, self.alpha_ = self._optimize_parameters(y_values)

        return self

    def _optimize_parameters(self, y):
        n = self.support_labels.shape[0]

        omega = np.multiply(y @ y.T, self.K_)

        A = np.block([
            [np.array([[0.]]), y.T],
            [y, omega + (1 / self.gamma) * np.eye(n)]
        ])

        B = np.ones((n + 1, 1))
        B[0] = 0

        try:
            z = lsmr(A, B.ravel())[0]
        except Exception:
            z = (np.linalg.pinv(A) @ B).ravel()

        bias = z[0]
        alpha = z[1:]
        return bias, alpha

    def predict(self, X):
        if not hasattr(self, 'support_vectors_'):
            raise NotFittedError("This LSSVC instance is not fitted yet.")

        K = self.kernel_func(self.support_vectors_, X)

        if len(self.y_labels) > 2:
            n_classes = len(self.y_labels)
            scores = np.zeros((X.shape[0], n_classes))

            for i in range(n_classes):
                y_values = np.where(self.support_labels == self.y_labels[i], +1, -1)
                scores[:, i] = np.dot(self.alpha_[i] * y_values, K) + self.bias_[i]

            predictions = np.argmax(scores, axis=1)
            y_pred_labels = np.array([self.y_labels[i] for i in predictions])
        else:
            y_values = np.where(self.support_labels == self.y_labels[0], +1, -1)
            scores = np.dot(self.alpha_ * y_values, K) + self.bias_
            y = np.sign(scores)
            y_pred_labels = np.where(y == -1, self.y_labels[1], self.y_labels[0])

        return y_pred_labels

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
        A = self.alpha_.reshape(-1, 1) @ self.alpha_.reshape(1, -1)
        W = A * self.K_
        return np.sqrt(np.sum(np.diag(W)))