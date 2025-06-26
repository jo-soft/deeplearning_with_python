import marimo

__generated_with = "0.13.15"
app = marimo.App(width="medium")


@app.cell
def _():
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import train_test_split
    return np, pd, train_test_split


@app.cell
def _(pd):
    df = pd.read_csv('https://raw.githubusercontent.com/lazyprogrammer/machine_learning_examples/refs/heads/master/ann_logistic_extra/ecommerce_data.csv')
    raw_data = df.to_numpy()

    df
    return df, raw_data


@app.cell
def _(df, np, pd, raw_data):
    count, size = raw_data.shape
    # + 2 instead of +3 because size is based on raw_data -  two columns can be overwritten, two are added
    X = np.zeros((count, size + 2))
    X[:, :(size - 1)] = raw_data[:, :-1]
    # 1-hot encoding for time of day
    X[:, -4:] = pd.get_dummies(df['time_of_day'], dtype=np.int32)

    # normalize column 1 and 2
    mean = df[['n_products_viewed', 'visit_duration']].mean(axis='rows')
    std = df[['n_products_viewed', 'visit_duration']].std(axis='rows')

    X[:, 1] = X[:, 1] - mean['n_products_viewed'] / std['n_products_viewed']
    X[:, 2] = X[:, 2] - mean['visit_duration'] / std['visit_duration']

    Y = raw_data[:, -1]
    return X, Y


@app.cell
def _(X, Y, train_test_split):
    X_train, X_test, Y_train, Y_test = train_test_split(X,Y)
    return X_train, Y_train


@app.cell
def _(np):
    def soft_max(X):
        expX = np.exp(X)
        return expX / expX.sum(axis=1, keepdims=True)

    def forward(X, Ws, Bs, activation=np.tanh): 
        for (W,B) in zip(Ws[:-1], Bs[:-1]):
            X = activation(X.dot(W) + B)
        return soft_max(X.dot(Ws[-1]) + Bs[-1])

    def calc_classification_rate(p, y):
        return np.mean(p == y)
    return calc_classification_rate, forward


@app.cell
def _(X, Y, np):
    n_hidden_layers = 1
    n_neuro_per_hidden_layer = 5
    n_inputs = X.shape[1]
    n_outputs = len(set(Y))

    Ws = [
        np.random.randn(n_inputs, n_neuro_per_hidden_layer),
        np.random.randn(n_neuro_per_hidden_layer, n_outputs)
    ]
    Bs = [
        np.zeros(n_hidden_layers),
        np.zeros(n_outputs)
    ]
    return Bs, Ws


@app.cell
def _(Bs, Ws, X_train, forward, np):
    result = forward(X_train, Ws, Bs)
    predictions = np.argmax(result, axis=1)
    return (predictions,)


@app.cell
def _(Y_train, calc_classification_rate, predictions):
    calc_classification_rate(predictions, Y_train)
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
