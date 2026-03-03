import os
import numpy as np
from matplotlib import pyplot as plt
import util

from linear_model import LinearModel

def plotdata(y_label,y_pred,title):
    plt.plot(y_label, 'go', label='label')
    plt.plot(y_pred, 'rx', label='prediction')
    plt.suptitle(title, fontsize=12)
    plt.legend(loc='upper left')
    plt.show()


def main(lr, train_path, eval_path, pred_path):
    """Problem 3(d): Poisson regression with gradient ascent.

    Args:
        lr: Learning rate for gradient ascent.
        train_path: Path to CSV file containing dataset for training.
        eval_path: Path to CSV file containing dataset for evaluation.
        pred_path: Path to save predictions.
    """
    # Load training set
    x_train, y_train = util.load_dataset(train_path, add_intercept=True)
    x_valid, y_valid = util.load_dataset(eval_path, add_intercept=True)
    # The line below is the original one from Stanford. It does not include the intercept, but this should be added.
    # x_train, y_train = util.load_dataset(train_path, add_intercept=False)

    # *** START CODE HERE ***
    # Fit a Poisson Regression model
    # Run on the validation set, and use np.savetxt to save outputs to pred_path
    pos = PoissonRegression()
    pos.step_size = lr
    pos.max_iter = 10000
    pos.verbose = True

    #对y_trian要进行处理,目的是符合Poisson分布，那就用指数处理
    pos.fit(x_train, y_train)
    plotdata(y_train,pos.predict(x_train),'Training set')
    plotdata(y_valid, pos.predict(x_valid), 'Valid set')

    print("参数为： ", pos.theta)
    if eval_path and not os.path.exists(eval_path):
        os.makedirs(os.path.dirname(eval_path), exist_ok=True)
    np.savetxt(pred_path, pos.predict(x_valid), delimiter=',')
    # *** END CODE HERE ***


class PoissonRegression(LinearModel):
    """Poisson Regression.

    Example usage:
        > clf = PoissonRegression(step_size=lr)
        > clf.fit(x_train, y_train)
        > clf.predict(x_eval)
    """

    def fit(self, x, y):
        """Run gradient ascent to maximize likelihood for Poisson regression.

        Args:
            x: Training example inputs. Shape (m, n).
            y: Training example labels. Shape (m,).
        """
        def exp(theta,x):
            return np.exp(x @ theta)

        # *** START CODE HERE ***
        iter = 1
        m,n = x.shape
        if self.theta is None:
            self.theta = np.zeros(x.shape[1])
        while iter <= self.max_iter:
            #注意这里的迭代是要除以m的，也就是每个样本的损失
            step = self.step_size/m * (y - exp(self.theta,x)) @ x
            self.theta += step
            if self.verbose:
                print(f'iter {iter}, theta{self.theta}')
            if np.linalg.norm(step) < self.eps:
                break
            iter+=1;
        # *** END CODE HERE ***

    def predict(self, x):
        """Make a prediction given inputs x.

        Args:
            x: Inputs of shape (m, n).

        Returns:
            Floating-point prediction for each input, shape (m,).
        """
        # *** START CODE HERE ***
        return np.exp(x @ self.theta)
        # *** END CODE HERE ***
