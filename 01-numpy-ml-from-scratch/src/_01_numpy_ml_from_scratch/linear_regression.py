import numpy as np


class LinearRegression:
    def __init__(self, epochs=1000, learning_rate=0.01):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.W = None
        self.b = None
        self.mean_ = None
        self.std_ = None

    def _scale(self, X):
        return (X - self.mean_) / self.std_

    def predict(self, X):
        X_scaled = self._scale(np.asarray(X, dtype=float))
        return np.dot(X_scaled, self.W) + self.b

    def compute_gradients(self, n_sample, X, y, y_hat):
        dw = (2 / n_sample) * (X.T @ (y_hat - y))
        db = (2 / n_sample) * np.sum(y_hat - y)

        return dw, db

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)

        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        X_scaled = self._scale(X)

        n_sample, n_features = X_scaled.shape
        self.W = np.zeros(n_features)
        self.b = 0.0

        for _ in range(self.epochs):

            # forward propagation
            y_hat = np.dot(X_scaled, self.W) + self.b

            # calculate gradients
            dw, db = self.compute_gradients(n_sample, X_scaled, y, y_hat)

            # update
            self.W -= self.learning_rate * dw
            self.b -= self.learning_rate * db

