import pandas as pd
import numpy as np
from pandas.api.types import is_numeric_dtype
import matplotlib.pyplot as plt


def gen_label_table(data):
    label_table = {}
    
    for field in data.columns.tolist()[:-1]:  # remove the output column
        if not is_numeric_dtype(data[field]):
            label_table[field] = []
    
    for index, row in data.iterrows():
        for col, val in list(row.items())[:-1]:
            if col in label_table and val not in label_table[col]:
                label_table[col].append(val)
    
    return label_table


def numeric_data_gen(data, label_table):
    for field in data.columns.tolist()[:-1]: #each column ttype
        if not is_numeric_dtype(data[field]):
            data[field] = data[field].apply(lambda x: label_table[field].index(x))
    return data


def fit_linear_regression(x, y, learning_rate=0.000005, epsilon=0.9):
    regression = np.c_[x, np.ones(len(x))]
    weights = np.ones(regression.shape[1])
    norma = 1

    y = np.array(y)

    while norma > epsilon:
        y_pred = regression @ weights.T
        #print(y[0] - y_pred[0])
        #y_pred = np.array(y_pred)

        partial = regression.T @ (y - y_pred)
        #print(partial)
        norma = np.linalg.norm(partial)  # use L2 norm
        print(norma)

        weights = weights + (learning_rate * partial)

        if np.isnan(norma):
            print("Try smaller learning rate")
            return
    return weights


def predict(w, x):
    return w[:-1] @ np.array(x).T + w[-1]
    #x = np.c_[x, np.ones(len(x))]  # Add bias column
    #return x @ w

def mse(y, y_pred, output_file="error.csv"):
    # Calculate Mean Squared Error
    #print(float(len(y)))
    mse_value = np.sum(np.square(y - y_pred)) / float(len(y))
    
    # Write y_pred into a CSV file
    #df = pd.DataFrame({'Error': np.square(y - y_pred)})
    #df.to_csv(output_file, index=False)
    return mse_value

def run():
    data = pd.read_csv('Car.csv')
    label_table = gen_label_table(data)
    target = data['selling_price']
    non_numeric = list(label_table.keys()) + ['owner']
    # Apply one-hot encoding
    data = pd.get_dummies(data.drop(columns=['selling_price']), columns=non_numeric)
    data['charges'] = target
    
    # Extract features and normalize
    x = data.iloc[:, :-1].to_numpy()
    #x = (x - np.mean(x, axis=0)) / (np.std(x, axis=0) + 1e-8)
    #Normalizing X:
    for i in range(x.shape[1]):
        column_i = x[:, i]  # Extract the column
        std = np.std(column_i)  # Compute standard deviation
        mean = np.mean(column_i)  # Compute mean
        x[:, i] = (column_i - mean) / std  # Normalize and update the column in x
    
    # Extract target
    y = data.iloc[:, -1].to_numpy()
    
    # Train model
    w = fit_linear_regression(x, y)
    
    # Evaluate
    predictions = predict(w, x)
    print("MSE:", mse(y, predictions))
    residuals = y - predictions
    plt.scatter(predictions, residuals, alpha=0.5)
    plt.axhline(0, color='r', linestyle='--')
    plt.xlabel("Predicted")
    plt.ylabel("Residuals")
    plt.title("Residuals vs Predicted")
    #plt.show()


if __name__ == '__main__':
    run()
