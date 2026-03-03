import math
import os

import numpy as np
import util

from linear_model import LinearModel


def main(train_path, eval_path, pred_path):
    """Problem 1(e): Gaussian discriminant analysis (GDA)

    Args:
        train_path: Path to CSV file containing dataset for training.
        eval_path: Path to CSV file containing dataset for evaluation.
        pred_path: Path to save predictions.
    """
    # Load dataset
    x_train, y_train = util.load_dataset(train_path, add_intercept=False)
    x_test, y_test = util.load_dataset(eval_path, add_intercept=False)
    # *** START CODE HERE ***
    gda = GDA()
    gda.fit(x_train, y_train)
    y_pred = gda.predict(x_test)
    print("参数为： ", gda.theta)
    print("训练集准确率为： ", np.mean(gda.predict(x_train) == y_train))
    print("测试集准确率为： ", np.mean(gda.predict(x_test) == y_test))

    #GDA可以化成sigmoid函数格式
    cov_inv = np.linalg.inv(gda.theta['cov'])
    mu0 = gda.theta['u0']
    mu1 = gda.theta['u1']
    phi= gda.theta['phi']
    theta1 = np.dot(cov_inv, mu1-mu0)
    theta0 = 0.5*np.dot(np.dot((mu0+mu1),cov_inv), mu0-mu1) - math.log(1/phi-1)
    theta = np.insert(theta1, 0,theta0)

    #做出图片
    # util.plot(util.add_intercept(x_train), y_train,theta,save_path="output/p01e_pred_21.png")
    # util.plot(util.add_intercept(x_test), y_test,theta,save_path="output/p01e_pred_22.png")

    # 保存预测结果
    if pred_path and not os.path.exists(pred_path):
        os.makedirs(os.path.dirname(pred_path), exist_ok=True)
    np.savetxt(pred_path, y_pred, delimiter=',')




    # *** END CODE HERE ***


class GDA(LinearModel):
    """Gaussian Discriminant Analysis.

    Example usage:
        > clf = GDA()
        > clf.fit(x_train, y_train)
        > clf.predict(x_eval)
    """
    #生成式算法，算的是x的分布，即属于某一类的x的数据应该是在一个范围之内
    def fit(self, x, y):
        """Fit a GDA model to training set given by x and y.

        Args:
            x: Training example inputs. Shape (m, n).
            y: Training example labels. Shape (m,).

        Returns:
            theta: GDA model parameters.
        """
        # *** START CODE HERE ***
        data_num = x.shape[0]
        feature_num = x.shape[1]

        #GDA算法，高斯判别算法，使用4个参数u0，u1，协方差阵Σ，伯努利分布参数Φ
        #均值u0，u1
        sum0=0
        sum1=0
        y_0 = 0
        y_1=0
        for i in range(data_num):
            if y[i]==0:
                sum0 += x[i]
                y_0 += 1
            else:
                sum1+=x[i]
                y_1+=1
        u0,u1=sum0/y_0,sum1/y_1
        #协方差阵Σ
        cov = np.zeros((feature_num, feature_num))
        for i in range(data_num):
            if y[i]==0:
                cov += np.outer(x[i]-u0,(x[i]-u0).T)
            else:
                cov += np.outer(x[i]-u1,(x[i]-u1).T)
        cov /= data_num
        #伯努利分布参数Φ
        phi = y_1/data_num
        self.theta = {
            'u0': u0,
            'u1': u1,
            'cov': cov,
            'phi': phi,
        }
        # *** END CODE HERE ***

    def predict(self, x):
        """Make a prediction given new inputs x.

        Args:
            x: Inputs of shape (m, n).

        Returns:
            Outputs of shape (m,).
        """
        # *** START CODE HERE ***
        def gaussian_pdf(x, mu, sigma):
            """
            计算多元高斯分布的概率密度函数
            """
            d = len(mu)/2
            sigma_inv = np.linalg.inv(sigma)
            sigma_det = np.linalg.det(sigma)

            # 计算指数部分
            diff = x - mu
            exponent = -0.5 * np.dot(np.dot(diff, sigma_inv), diff)

            # 计算归一化常数
            normalization = 1.0 / math.sqrt((2 * math.pi) ** d * sigma_det)

            return normalization * math.exp(exponent)

        u0,u1,cov,phi=self.theta['u0'],self.theta['u1'],self.theta['cov'],self.theta['phi']
        data_num = x.shape[0]
        y_pred = np.zeros(data_num)
        for i in range(data_num):
            p_x_given_0 = gaussian_pdf(x[i], u0, cov)
            p_x_given_1 = gaussian_pdf(x[i], u1,cov)
            # 计算后验概率的分子部分
            p_0 = p_x_given_0 * (1 - phi)
            p_1 = p_x_given_1 * phi
            # 归一化得到真正的概率
            total = p_0 + p_1
            p_0_normalized = p_0 / total
            p_1_normalized = p_1 / total
            if p_0_normalized <= p_1_normalized:
                y_pred[i] = 1
            else:
                y_pred[i] = 0
        return y_pred
        # *** END CODE HERE
