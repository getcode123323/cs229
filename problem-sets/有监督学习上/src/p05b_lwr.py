

import matplotlib.pyplot as plt
import numpy as np
import util

from linear_model import LinearModel

def plotdata(x,y_label,y_pred,title):
    plt.plot(x[:,-1],y_label, 'bx', label='label')
    plt.plot(x[:,-1],y_pred, 'ro', label='prediction')
    plt.suptitle(title, fontsize=12)
    plt.legend(loc='upper left')
    plt.show()

def main(tau, train_path, eval_path):
    """Problem 5(b): Locally weighted regression (LWR)

    Args:
        tau: Bandwidth parameter for LWR.
        train_path: Path to CSV file containing dataset for training.
        eval_path: Path to CSV file containing dataset for evaluation.
    """
    # Load training set
    x_train, y_train = util.load_dataset(train_path, add_intercept=True)
    x_val, y_val = util.load_dataset(eval_path, add_intercept=True)
    lwr = LocallyWeightedLinearRegression(tau)
    lwr.fit(x_train, y_train)
    y_pred_train = lwr.predict(x_train)
    y_pred_val = lwr.predict(x_val)
    plotdata(x_train, y_train, y_pred_train, 'lwr training predictions')
    plotdata(x_val,y_val,y_pred_val,'lwr validation predictions')
    #mse计算，MSE = E（(y-y_pred)**2）
    print(f"MSE:{np.mean((y_val - y_pred_val)**2)}")


    # *** START CODE HERE ***
    # Fit a LWR model
    # Get MSE value on the validation set
    # Plot validation predictions on top of training set
    # No need to save predictions
    # Plot data

    # *** END CODE HERE ***


class LocallyWeightedLinearRegression(LinearModel):
    """Locally Weighted Regression (LWR).

    Example usage:
        > clf = LocallyWeightedLinearRegression(tau)
        > clf.fit(x_train, y_train)
        > clf.predict(x_eval)
    """

    def __init__(self, tau):
        super(LocallyWeightedLinearRegression, self).__init__()
        self.tau = tau
        self.x = None
        self.y = None

    def fit(self, x, y):
        """Fit LWR by saving the training set.

        """
        # *** START CODE HERE ***
        #没有参数训练
        self.x = x
        self.y = y
        # *** END CODE HERE ***

    def predict(self, x):
        """Make predictions given inputs x.

        Args:
            x: Inputs of shape (m, n).

        Returns:
            Outputs of shape (m,).
        """
        # *** START CODE HERE ***
        def weight_function(x,y,tau):
            return np.exp(-0.5*np.dot(x-y, x-y)/tau**2)

        x_train = self.x
        y_train = self.y

        data_num = x.shape[0]
        y_pred = np.zeros(data_num)

        for i in range(data_num):
            W=np.zeros((x_train.shape[0],x_train.shape[0]))
            for j in range(x_train.shape[0]):
                    W[j][j] = weight_function(x_train[j],x[i],self.tau)
            X_W_X_inv = np.linalg.inv(x_train.T @ W @ x_train)
            X_W_y = x_train.T @ W @ y_train
            theta = X_W_X_inv @ X_W_y
            y_pred[i] = np.dot(theta, x[i])
        return y_pred
        # *** END CODE HERE ***
