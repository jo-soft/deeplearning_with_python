import marimo

__generated_with = "0.13.15"
app = marimo.App(width="medium")


@app.cell
def _():
    import numpy as np
    import matplotlib.pyplot as plt
    return (np,)


@app.cell
def _(np):
    NClasses = 500

    # classes
    X1 = np.random.randn(NClasses, 2) + np.array([0, -2])
    X2 = np.random.randn(NClasses, 2) + np.array([2, 2])
    X3 = np.random.randn(NClasses, 2) + np.array([-2, -2])

    X = np.vstack([X1, X2, X3])

    # labels
    Y = np.array([0] * NClasses + [1] * NClasses + [2] * NClasses)
    return X, Y


@app.cell
def _(np):
    D = 2
    # number of hidden layers
    H = 3
    # number of classes, e.g. outouts
    K = 3

    # Weights

    # weights between input and hidden layer
    W1 = np.random.randn(D, H)
    B1 = np.random.randn(H)

    # Weights between hidden layer and outputs
    W2 = np.random.randn(H, K)
    B2 = np.random.randn(K)
    return B1, B2, W1, W2


@app.cell
def _(np):
    def forward(x, w1, w2, b1,b2):
        # sigmoid activation function
        z = 1 / ( 1 + np.exp(- x.dot(w1) + b1))

        # softmax for second layer

        a = z.dot(w2) + b2
        exp_a = np.exp(a)
        return exp_a / exp_a.sum(axis=1, keepdims=True)
    return (forward,)


@app.cell
def _(np):
    def classification_rate(y,p):
        n_correct = np.equal(y,p).sum()
        n_total = len(y)

        return n_correct / n_total    
    return (classification_rate,)


@app.cell
def _(B1, B2, W1, W2, X, forward, np):
    out = forward(x=X, w1=W1, b1=B1, w2=W2, b2=B2)
    result = np.argmax(out, axis=1)
    return (result,)


@app.cell
def _(result):
    result
    return


@app.cell
def _(Y, classification_rate, result):
    classification_rate(Y, result)
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
