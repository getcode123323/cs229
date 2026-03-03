import math
import os

import numpy as np
import util
from linear_model import LinearModel


def main(train_path, eval_path, pred_path):
    """Problem 1(b): Logistic regression with Newton's Method.

    Args:
        train_path: Path to CSV file containing dataset for training.
        eval_path: Path to CSV file containing dataset for evaluation.
        pred_path: Path to save predictions.
    """
    x_train, y_train = util.load_dataset(train_path, add_intercept=True)
    x_test, y_test = util.load_dataset(eval_path, add_intercept=True)
    # *** START CODE HERE ***
    clf = LogisticRegression()
    clf.verbose=False
    clf.fit(x_train, y_train)
    # util.plot(x_train, y_train, save_path='output/p01b_pred_11.png', theta=clf.theta)
    print("参数为： ", clf.theta)
    print("训练集准确率为： ", np.mean(clf.predict(x_train) == y_train))
    y_pred = clf.predict(x_test)
    # util.plot(x_test, y_test, save_path='output/p01b_pred_12.png', theta=clf.theta)
    print("测试集准确率为： ", np.mean(clf.predict(x_test) == y_test))
    # 保存预测结果
    if pred_path and not os.path.exists(pred_path):
        os.makedirs(os.path.dirname(pred_path), exist_ok=True)
    np.savetxt(pred_path, y_pred, delimiter=',')
    # *** END CODE HERE ***


class LogisticRegression(LinearModel):
    """Logistic regression with Newton's Method as the solver.

    Example usage:
        > clf = LogisticRegression()
        > clf.fit(x_train, y_train)
        > clf.predict(x_eval)
    """
    def sigmoid(self, val):
        """
        数值稳定的Sigmoid函数
        """
        # 处理极端值
        if val > 500:
            return 0.9999999999999999
        if val < -500:
            return 1e-15
        # 正常计算
        if val >= 0:
            result = 1.0 / (1.0 + math.exp(-val))
        else:
            exp_val = math.exp(val)
            result = exp_val / (1.0 + exp_val)
        # 确保数值稳定性
        return max(1e-15, min(0.9999999999999999, result))

    def fit(self, x, y):
        """Run Newton's Method to minimize J(theta) for logistic regression.

        Args:
            x: Training example inputs. Shape (m, n).
            y: Training example labels. Shape (m,).
        """
        # *** START CODE HERE ***

        data_num = x.shape[0]
        feature_num = x.shape[1]
        max_iter = self.max_iter
        if self.theta is None:
            self.theta = np.zeros(feature_num)
        FirstDerivative = np.zeros(feature_num, dtype=x.dtype)
        SecondDerivative = np.zeros((feature_num,feature_num), dtype=x.dtype)
        #使用牛顿法，即似然函数的二阶导和一阶导求解，包含两部分
        for iter in range(max_iter):
            # 1.一阶导
            # 修正后的梯度计算
            for i in range(feature_num):
                derivative_accumulator = 0  # 改名为accumulator更清晰
                for j in range(data_num):
                    # 计算第j个样本的预测值
                    prediction = self.sigmoid(np.dot(x[j], self.theta))
                    # 累加到当前特征i的梯度
                    derivative_accumulator += (prediction - y[j]) * x[j][i]
                FirstDerivative[i] = derivative_accumulator  # 赋值所有样本的累加结果
            # 平均梯度（可选）
            FirstDerivative /= data_num

            #2.二阶导，Hessian矩阵
            for i in range(feature_num):
                for j in range(feature_num):
                    derivative2 = 0  # 在每个(i,j)对开始时初始化一次
                    for k in range(data_num):
                        temp = self.sigmoid(np.dot(x[k], self.theta))
                        # 修正索引：应该是 x[k][i] 和 x[k][j]
                        derivative2 += temp * (1 - temp) * x[k][i] * x[k][j]
                    SecondDerivative[i][j] = derivative2
            SecondDerivative /= data_num
            #3.梯度下降
            invrse_Hessian = np.linalg.inv(SecondDerivative)
            self.theta -= np.dot(invrse_Hessian,FirstDerivative)
            loss = 0
            for k in range(data_num):
                temp1 = math.log(self.sigmoid(np.dot(x[k], self.theta)))
                temp2 = math.log(1 - self.sigmoid(np.dot(x[k], self.theta)))
                loss+=(y[k]*temp1+(1-y[k])*temp2)
            loss /= data_num
            loss = -loss
            if self.verbose:
                print(f"iter:{iter}  loss: {loss}")
            if loss < self.eps:
                break
        # *** END CODE HERE ***

    def predict(self, x):
        """Make a prediction given new inputs x.

        Args:
            x: Inputs of shape (m, n).

        Returns:
            Outputs of shape (m,).
        """
        # *** START CODE HERE ***
        return x @ self.theta>=0

        # *** END CODE HERE ***
