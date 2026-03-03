import math
import os

import numpy as np
import util

from p01b_logreg import LogisticRegression

# Character to replace with sub-problem letter in plot_path/pred_path
WILDCARD = 'X'


def main(train_path, valid_path, test_path, pred_path):
    """Problem 2: Logistic regression for incomplete, positive-only labels.

    Run under the following conditions:
        1. on y-labels,
        2. on l-labels,
        3. on l-labels with correction factor alpha.

    Args:
        train_path: Path to CSV file containing training set.
        valid_path: Path to CSV file containing validation set.
        test_path: Path to CSV file containing test set.
        pred_path: Path to save predictions.
    """
    pred_path_c = pred_path.replace(WILDCARD, 'c')
    pred_path_d = pred_path.replace(WILDCARD, 'd')
    pred_path_e = pred_path.replace(WILDCARD, 'e')

    # *** START CODE HERE ***
    # Part (c): Train and test on true labels
    # Make sure to save outputs to pred_path_c
    x_train,t_train = util.load_dataset(train_path,'t',True)
    x_test,t_test = util.load_dataset(test_path,'t',True)
    clf1 = LogisticRegression()
    clf1.verbose=False
    clf1.fit(x_train, t_train)
    y_pred = clf1.predict(x_test)
    if pred_path_c and not os.path.exists(pred_path_c):
        os.makedirs(os.path.dirname(pred_path), exist_ok=True)
    np.savetxt(pred_path_c, y_pred, delimiter=',')
    util.plot(x_test, t_test, clf1.theta,save_path='output/p02c_pred.png')
    print("Theta is: ", clf1.theta)
    print("The accuracy on training set is: ", np.mean(t_train == clf1.predict(x_train)))


    # Part (d): Train on y-labels and test on true labels
    x_train,y_train = util.load_dataset(train_path,'y',True)
    x_test,y_test = util.load_dataset(test_path,'y',True)
    clf2 = LogisticRegression()
    clf2.verbose = False
    clf2.fit(x_train,y_train)
    y_pred = clf2.predict(x_test)
    if pred_path_c and not os.path.exists(pred_path_c):
        os.makedirs(os.path.dirname(pred_path_c), exist_ok=True)
    np.savetxt(pred_path_d, y_pred, delimiter=',')
    util.plot(x_test, y_test, clf2.theta,save_path='output/p02d_pred.png')
    print("Theta is: ", clf2.theta)
    print("The accuracy on training set is: ", np.mean(y_train == clf1.predict(x_train)))
    # Make sure to save outputs to pred_path_d


    # Part (e): Apply correction factor using validation set and test on true labels
    x_valid,y_valid = util.load_dataset(valid_path,'y',True)
    v_plus_num = 0
    clf3 = LogisticRegression()
    clf3.verbose = False
    clf3.fit(x_valid, y_valid)
    prob_clf2 = np.zeros(x_train.shape[0])
    sum = 0;
    for i in range(x_valid.shape[0]):
        yita1 = clf3.theta @ x_valid[i]
        prob1 = 1 / (1 + math.exp(-yita1))
        yita2 = clf2.theta @ x_test[i]
        prob2  = 1 / (1 + math.exp(-yita2))
        prob_clf2[i] = prob2
        if y_valid[i] == 1:
            v_plus_num += 1
            sum += prob1
    #p(y=1|t=1)
    correction = sum / v_plus_num
    #每个概率都做了一个修正
    prob_clf2 /= correction
    y_pred = np.zeros(x_test.shape[0])
    for i in range(x_test.shape[0]):
        if prob_clf2[i] >= 0.5:
            y_pred[i] = 1
        else:
            y_pred[i] = 0
    if pred_path_e and not os.path.exists(pred_path_e):
        os.makedirs(os.path.dirname(pred_path_c), exist_ok=True)
    np.savetxt(pred_path_e, y_pred, delimiter=',')
    util.plot(x_test, y_test, clf2.theta,correction=correction,save_path='output/p02d_pree.png')
    # Plot and use np.savetxt to save outputs to pred_path_e
    # *** END CODER HERE

