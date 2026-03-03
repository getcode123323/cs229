import math
import os

import matplotlib.pyplot as plt
import numpy as np
import util

from p05b_lwr import LocallyWeightedLinearRegression,plotdata


def main(tau_values, train_path, valid_path, test_path, pred_path):
    """Problem 5(b): Tune the bandwidth paramater tau for LWR.

    Args:
        tau_values: List of tau values to try.
        train_path: Path to CSV file containing training set.
        valid_path: Path to CSV file containing validation set.
        test_path: Path to CSV file containing test set.
        pred_path: Path to save predictions.
    """
    # Load training set
    x_train, y_train = util.load_dataset(train_path, add_intercept=True)
    x_valid, y_valid = util.load_dataset(valid_path, add_intercept=True)
    x_test, y_test = util.load_dataset(test_path, add_intercept=True)
    lowest_mse = math.inf
    best_tau = tau_values[0]
    for tau in tau_values:
        lrw = LocallyWeightedLinearRegression(tau)
        lrw.fit(x_train, y_train)
        y_pred = lrw.predict(x_valid)
        mse = np.mean((y_pred - y_valid)**2)
        if mse < lowest_mse:
            lowest_mse = mse
            best_tau = tau
        plotdata(x_valid,y_valid,y_pred,'lwr validation predictions')
    lrw = LocallyWeightedLinearRegression(best_tau)
    lrw.fit(x_train, y_train)
    y_pred = lrw.predict(x_test)
    if pred_path and not os.path.exists(pred_path):
        os.makedirs(os.path.dirname(pred_path), exist_ok=True)
    np.savetxt(pred_path, y_pred, delimiter=',')
    plotdata(x_test, y_test, y_pred, f'Test Set (MSE = {np.mean((y_pred - y_test) ** 2)})')
    # *** START CODE HERE ***
    # Search tau_values for the best tau (lowest MSE on the validation set)
    # Fit a LWR model with the best tau value
    # Run on the test set to get the MSE value
    # Save predictions to pred_path
    # Plot data
    # *** END CODE HERE ***
