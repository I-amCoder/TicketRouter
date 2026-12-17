"""Multi-class logistic (softmax) regression trained with batch gradient descent, from scratch.

Implements the course's Loss Function + Gradient Descent lectures directly:
    z = XW + b,  p = softmax(z)
    loss = cross-entropy = -mean(sum(y * log p)) + (lambda/2)||W||^2
    dW = X^T (p - y) / n + lambda W,   db = mean(p - y)
    W <- W - lr * dW
"""
import numpy as np


class SoftmaxRegressionGD:
    def __init__(self, lr=1.0, epochs=300, l2=1e-4, verbose=False):
        self.lr, self.epochs, self.l2, self.verbose = lr, epochs, l2, verbose
        self.loss_history = []

    @staticmethod
    def _softmax(z):
        z = z - z.max(axis=1, keepdims=True)          # numerical stability
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        idx = np.searchsorted(self.classes_, y)
        n, d = X.shape
        k = len(self.classes_)
        Y = np.zeros((n, k)); Y[np.arange(n), idx] = 1   # one-hot
        self.W = np.zeros((d, k)); self.b = np.zeros(k)
        for epoch in range(self.epochs):
            P = self._softmax(X @ self.W + self.b)
            loss = -np.mean(np.sum(Y * np.log(P + 1e-12), axis=1)) + self.l2 / 2 * np.sum(self.W ** 2)
            self.loss_history.append(loss)
            G = P - Y                                   # gradient of loss wrt z
            dW = np.asarray(X.T @ G) / n + self.l2 * self.W
            db = G.mean(axis=0)
            self.W -= self.lr * dW
            self.b -= self.lr * db
            if self.verbose and epoch % 50 == 0:
                print(f"epoch {epoch:4d}  loss {loss:.4f}")
        return self

    def predict_proba(self, X):
        return self._softmax(X @ self.W + self.b)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
