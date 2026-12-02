from _01_numpy_ml_from_scratch.linear_regression import LinearRegression
import numpy as np

def test_linear_regression():

    rng = np.random.default_rng(seed=42)

    X = rng.uniform(0, 100, size=(100, 1))

    noise = rng.normal(0, 5, size=100)

    y = 3 * X[:, 0] + 5 + noise

    model = LinearRegression()
    model.fit(X,y)
    predictions = model.predict([[10], [20], [30], [40]])
    print(predictions)
    print("actual values", [35, 65, 95, 125])

test_linear_regression()
