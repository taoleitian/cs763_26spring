# KNN与KDE方法对比实验

本实验旨在对比K最近邻(KNN)和核密度估计(KDE)两种方法在合成负例任务上的性能差异。

## 实验背景

在许多机器学习任务中，我们需要为正例样本合成对应的负例。一种常见的方法是利用已知的正负例对中的"转移向量"(正例-负例)来指导合成过程。本实验比较了两种利用转移向量的方法：

1. **KNN方法**：使用K个最近邻的转移向量的简单平均
2. **KDE方法**：使用核密度估计对K个最近邻的转移向量进行加权平均

## 方法说明

### KNN方法

KNN方法的步骤如下：
1. 对于每个目标正例，找到K个最相似的已知正例
2. 获取这K个已知正例对应的转移向量
3. 对这K个转移向量进行简单平均
4. 将平均后的转移向量应用于目标正例，得到合成负例

### KDE方法

KDE方法在KNN的基础上增加了权重：
1. 对于每个目标正例，找到K个最相似的已知正例
2. 获取这K个已知正例对应的转移向量
3. 基于相似度距离，使用核密度估计计算每个转移向量的权重
4. 对这K个转移向量进行加权平均
5. 将加权平均后的转移向量应用于目标正例，得到合成负例

## 实验设置

- **已知样本对数量**：从训练集中随机选择一部分样本作为已知的正负例对
- **目标正例**：剩余的样本作为目标正例，需要为其合成负例
- **评估指标**：合成负例与真实负例之间的余弦相似度
- **对比参数**：
  - 不同的K值：5, 10, 20, 50, 100
  - KDE参数：带宽(bandwidth)和核函数(kernel)

## 运行实验

使用以下命令运行对比实验：

```bash
./run_knn_vs_kde.sh
```

或者直接使用Python命令：

```bash
python kde.py --seed 42 --n_known_pairs 5000 --compare_knn_kde --compare_k_values 5,10,20,50,100
```

## 结果分析

实验结果包括：

1. **每个K值的对比结果**：
   - KNN和KDE方法在每个K值下的平均相似度和中位数相似度
   - 相似度分布直方图
   - 相对提升百分比

2. **趋势分析**：
   - 不同K值下KNN和KDE方法的性能趋势图
   - 最佳K值的确定

3. **最终结论**：
   - 哪种方法在哪些条件下表现更好
   - 最佳参数组合的推荐

## 输出文件说明

- `knn_vs_kde_comparison/comparison_k{k}_histogram.png`：每个K值下的相似度分布直方图
- `knn_vs_kde_comparison/comparison_k{k}_results.txt`：每个K值下的详细对比结果
- `knn_vs_kde_comparison/knn_vs_kde_trend.png`：不同K值下的性能趋势图
- `knn_vs_kde_comparison/overall_comparison_results.txt`：总体对比结果汇总

## 参考文献

1. Hjelm, R. D., et al. (2018). Learning deep representations by mutual information estimation and maximization. ICLR 2019.
2. Chen, T., et al. (2020). A simple framework for contrastive learning of visual representations. ICML 2020.
3. Parzen, E. (1962). On estimation of a probability density function and mode. The Annals of Mathematical Statistics, 33(3), 1065-1076. 