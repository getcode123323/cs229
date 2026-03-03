from matplotlib.image import imread
import matplotlib.pyplot as plt
import numpy as np
import os

def main():
    # 加载图像
    x = imread('../data/peppers-small.tiff')

    print(f"原始图像形状: {x.shape}")
    print(f"值范围: [{x.min():.3f}, {x.max():.3f}]")

    # 运行K-means获取16个颜色质心
    print("运行K-means获取颜色质心...")
    mu = k_means(x, 16)
    mu = np.array(mu)  # 转换为numpy数组
    print(f"获取到 {len(mu)} 个颜色质心")

    m, n, l = x.shape
    print("开始颜色压缩...")

    # 将每个像素替换为最近的质心颜色
    x_compressed = np.zeros_like(x)

    for i in range(m):
        for j in range(n):
            pixel = x[i, j]
            min_dist = np.inf
            best_k = 0

            # 寻找最近的质心
            for k in range(len(mu)):
                # 计算欧氏距离
                dist = np.linalg.norm(pixel - mu[k])
                if dist < min_dist:
                    min_dist = dist
                    best_k = k

            # 用最近的质心颜色替换
            x_compressed[i, j] = mu[best_k]

    print("转换完成")

    # 显示结果
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    axes[0].imshow(x)
    axes[0].set_title("Original Image")
    axes[0].axis('off')

    axes[1].imshow(x_compressed)
    axes[1].set_title(f"Compressed Image (16 colors)")
    axes[1].axis('off')

    plt.tight_layout()
    plt.show()


def k_means(x,K):
    """Problem 5(e): K-means Algorithm.

        See inline comments for instructions.

        Args:
            x: Design matrix of shape (m, 3).
            K: Number of clusters.

        Returns:
            return mu :shape of (k,3),clusters centroids.
        """
    loss_pre = None
    loss = None
    eps = 1e-5
    it = 0
    max_iter = 1000
    x= x.reshape(-1,3)
    m,n = x.shape
    #随机生成质心
    indices = np.random.choice(m, K, replace=False)
    mu = [x[i] for i in indices]
    c = np.zeros(m,dtype=int)
    while it < max_iter and ( loss_pre is None or np.abs(loss - loss_pre) >= eps):
        loss_pre = loss
        print(f"iteration{it}: ")
        #为每一个像素点找最近的质心
        for i in range(m):
            min = np.inf
            minIndex = 0
            for k in range(K):
                diff = x[i] - mu[k]
                dis = np.dot(diff, diff)
                if dis < min:
                    min = dis
                    minIndex = k
            c[i] = minIndex
        #更新质心
        for k in range(K):
            num = np.where(c==k)[0]
            if len(num) > 0:  # 添加这行检查
                mu[k] = np.sum(x[num], axis=0) / len(num)
            else:
                # 处理空簇
                mu[k] = x[np.random.randint(0, len(x))]  # 随机重新初始化
        #计算loss
        loss = 0
        for i in range(m):
            diff = x[i] - mu[c[i]]
            dis = np.dot(diff, diff)
            loss += dis
        loss /= m
        print(loss)
        it+=1
    return mu

if __name__ == '__main__':
    main()