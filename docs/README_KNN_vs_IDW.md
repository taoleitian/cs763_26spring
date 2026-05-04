# KNN与IDW方法对比实验

本实验旨在对比K最近邻(KNN)和反距离加权(IDW)两种方法在合成负例任务上的性能差异。

## 方法介绍

在转移向量合成负例的任务中，我们有两种主要方法：

1. **KNN方法**：简单地对K个最近邻的转移向量进行平均
2. **IDW方法**：使用反距离加权对K个最近邻的转移向量进行加权平均

### KNN方法

KNN方法非常直观，对于每个目标正例：

1. 找到K个最相似的已知正例
2. 获取这K个已知正例对应的转移向量（正例-负例）
3. 对这K个转移向量进行简单平均
4. 将平均后的转移向量应用到目标正例上，得到合成负例

### IDW方法

IDW（Inverse Distance Weighting，反距离加权）方法在KNN的基础上增加了权重：

1. 找到K个最相似的已知正例
2. 获取这K个已知正例对应的转移向量
3. 根据距离计算权重：w_i = (1/d_i^p) / sum(1/d_j^p)，其中d_i是距离，p是幂次参数
4. 对这K个转移向量进行加权平均
5. 将加权平均后的转移向量应用到目标正例上，得到合成负例

IDW方法的优势在于，它考虑了不同邻居的重要性，距离越近的邻居权重越大，从而可能产生更准确的合成结果。

## 实验设置

本实验的主要参数包括：

- 随机种子：用于确保结果可重现
- 已知样本对数量：用于训练的正负例对数量
- K值：考虑的最近邻数量
- IDW幂次参数：控制距离对权重的影响程度

## 运行实验

使用以下命令运行KNN和IDW对比实验：

```bash
./run_knn_vs_idw.sh
```

或者直接使用Python命令：

```bash
python kde.py --seed 42 --n_known_pairs 5000 --compare_knn_idw --compare_k_values 5,10,20,50,100 --idw_power 2.0
```

## 实验结果

实验将生成以下结果：

- KNN和IDW方法在每个K值下的平均相似度和中位数相似度
- 每个K值下合成负例与真实负例的相似度分布直方图
- 不同K值下KNN和IDW方法的性能趋势图

## 结果分析

通过对比KNN和IDW方法在不同K值下的性能，我们可以得出以下结论：

1. IDW方法是否优于KNN方法？
2. 最佳的K值是多少？
3. IDW方法的最佳幂次参数是多少？

## 输出文件

实验结果将保存在指定的输出目录中，主要包括：

- `knn_vs_idw_comparison/comparison_k{k}_histogram.png`：每个K值下的相似度分布直方图
- `knn_vs_idw_comparison/comparison_k{k}_results.txt`：每个K值下的详细对比结果
- `knn_vs_idw_comparison/knn_vs_idw_trend.png`：不同K值下的性能趋势图
- `knn_vs_idw_comparison/overall_comparison_results.txt`：总体对比结果汇总

## 参数调优

如果需要进一步调优IDW方法的参数，可以使用以下命令：

```bash
python kde.py --seed 42 --n_known_pairs 5000 --analyze_idw_params --k 20
```

这将分析不同幂次参数对IDW方法性能的影响，并找出最佳参数。 