import util
import numpy as np

from util import add_intercept


class LinearModel(object):
    """Base class for linear models."""

    def __init__(self, step_size=0.2, max_iter=100, eps=1e-5,
                 theta_0=None, verbose=True):
        """
        Args:
            step_size: Step size for iterative solvers only.
            max_iter: Maximum number of iterations for the solver.
            eps: Threshold for determining convergence.
            theta_0: Initial guess for theta. If None, use the zero vector.
            verbose: Print loss values during training.
        """
        self.theta = theta_0
        self.step_size = step_size
        self.max_iter = max_iter
        self.eps = eps
        self.verbose = verbose

    def fit(self, x, y):
        """Run solver to fit linear model.

        Args:
            x: Training example inputs. Shape (m, n).
            y: Training example labels. Shape (m,).
        """
        #使用多元线性模型进行训练，包括梯度下降算法
        #成功的第一个机器学习算法模型代码编写
        loss = 0
        data_num = x.shape[0]
        feature_num = x.shape[1]
        if self.theta is None:
            self.theta = np.zeros(feature_num, dtype=x.dtype)
        #使用了batch 梯度下降，也就是一次迭代使用所有数据
        for i in range(self.max_iter):
            for j in range(feature_num):
                derivative = 0
                for k in range(data_num):
                    derivative += np.dot(self.theta,x[k])*x[k][j]
                self.theta[j]-=self.step_size*derivative

            for k in range(data_num):
                loss += (np.dot(self.theta,x[k])-y[k])**2
            loss = loss/2
            if self.verbose:
                print('iter %d, loss %f' % (i, loss))
            if loss < self.eps:
                break


    def predict(self, x):
        """Make a prediction given new inputs x.

        Args:
            x: Inputs of shape (m, n).

        Returns:
            Outputs of shape (m,).
        """
        y_pred = np.zeros(x.shape[0], dtype=x.dtype)
        for i in range(x.shape[0]):
            y_pred[i] = np.dot(self.theta, x[i])
        return y_pred
