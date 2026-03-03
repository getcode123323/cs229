# Important note: you do not have to modify this file for your homework.
from matplotlib import pyplot as plt

import util
import numpy as np


def calc_grad(X, Y, theta):
    """Compute the gradient of the loss with respect to theta."""
    m, n = X.shape

    margins = Y * X.dot(theta)
    probs = 1. / (1 + np.exp(margins))
    #Ⅳ.加上了正则化项theta*2
    # grad = -(1./m) * (X.T.dot(probs * Y)) + 2 * theta
    grad = -(1. / m) * (X.T.dot(probs * Y))
    return grad


def logistic_regression(X, Y):
    """Train a logistic regression model."""
    m, n = X.shape
    theta = np.zeros(n)
    learning_rate = 0.1

    #i.调整学习率
    # learning_rate = 1e-15
    i = 0
    while True:
        i += 1
        prev_theta = theta
        grad = calc_grad(X, Y, theta)
        theta = theta - learning_rate * grad
        if i % 10000 == 0:
            # #ii.随时间调整学习率
            # learning_rate = learning_rate / i**2
            print(f'Finished {i} iterations, learning rate {learning_rate}')
        if np.linalg.norm(prev_theta - theta) < 1e-15:
            print('Converged in %d iterations' % i)
            break
    return

def plot(x, y, title):
    plt.figure()
    plt.plot(x[y == 1, -2], x[y == 1, -1], 'bx', linewidth=2)
    plt.plot(x[y == -1, -2], x[y == -1, -1], 'go', linewidth=2)
    plt.suptitle(title, fontsize=12)
    plt.show()

def main():
    print('==== Training model on data set A ====')
    Xa, Ya = util.load_csv('../data/ds1_a.csv', add_intercept=True)
    # logistic_regression(Xa, Ya)
    # plot(Xa, Ya, 'A')

    print('\n==== Training model on data set B ====')
    Xb, Yb = util.load_csv('../data/ds1_b.csv', add_intercept=False)
    #iii.线性缩放，标准化
    # means = np.mean(Xb, axis=0)  # 计算每列的均值
    # stds = np.std(Xb, axis=0)  # 计算每列的标准差
    # Xb = (Xb - means)/stds
    # print(Xb)
    # plot(Xb, Yb, 'B')

    #Ⅴ加入高斯噪声
    noise = np.random.normal(0, 1, Xb.shape)
    Xb = Xb + noise
    logistic_regression(Xb, Yb)


if __name__ == '__main__':
    main()
