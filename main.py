import numpy as np

class Perceptron:
    def __init__(self, inputs, lr=0.1):
        self.weights = np.zeros(inputs + 1)
        self.lr = lr

    def predict(self, x):
        x = np.insert(x, 0, 1)
        summation = np.dot(self.weights, x)
        return 1 if summation >= 0 else 0

    def train(self, X, y, epochs=10):
        for _ in range(epochs):
            for xi, target in zip(X, y):
                xi2 = np.insert(xi, 0, 1)
                pred = self.predict(xi)
                self.weights += self.lr * (target - pred) * xi2

if __name__ == "__main__":
    X = np.array([[0,0],[0,1],[1,0],[1,1]])
    y = np.array([0,1,1,1])  # OR gate
    p = Perceptron(inputs=2)
    p.train(X, y, epochs=10)

    for s in X:
        print(f"{s} -> {p.predict(s)}")
