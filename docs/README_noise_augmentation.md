# 基于高斯噪声数据增强的Bradley-Terry模型训练

本项目提供了一种基于高斯噪声数据增强的方法来增强Bradley-Terry模型的训练。通过在原始特征向量上添加高斯噪声，我们可以生成合成样本并与原始样本一起用于训练，从而增加训练数据的多样性和模型的泛化能力。

## 功能特点

- **高斯噪声合成样本**：在原始特征向量上添加高斯噪声生成新样本
- **灵活的配对策略**：
  - 支持原始配对模式（每个正例对应一个负例）
  - 支持全配对模式（所有正例与所有负例配对）
- **可调参数**：
  - 噪声强度（标准差）
  - 合成样本数量
  - 训练样本大小

## 使用方法

### 基本用法

```bash
python train_bt_noise.py \
    --train_data_path /path/to/train_data.npy \
    --test_data_path /path/to/test_data.npy \
    --multi_response_features_path /path/to/multi_response_features.npy \
    --multi_response_rewards_path /path/to/multi_response_rewards.npy \
    --save_path results_dir \
    --noise_std 0.1 \
    --synth_samples 1000
```

这将使用0.1的标准差生成1000个合成样本，并使用原始配对模式（一对一）进行训练。

### 全配对模式

```bash
python train_bt_noise.py \
    --train_data_path /path/to/train_data.npy \
    --test_data_path /path/to/test_data.npy \
    --multi_response_features_path /path/to/multi_response_features.npy \
    --multi_response_rewards_path /path/to/multi_response_rewards.npy \
    --save_path results_dir \
    --noise_std 0.1 \
    --synth_samples 500 \
    --use_all_pairs
```

这将创建(n+500)*(n+500)个训练样本对，其中n是原始训练样本的数量。所有正例与所有负例都会配对，大大增加了训练数据的多样性。

## 参数说明

| 参数 | 类型 | 默认值 | 说明 |
|-----|------|-------|------|
| `--train_data_path` | str | - | 训练数据路径 |
| `--test_data_path` | str | - | 测试数据路径 |
| `--multi_response_features_path` | str | - | 多响应特征路径 |
| `--multi_response_rewards_path` | str | - | 多响应奖励路径 |
| `--save_path` | str | '.' | 结果保存路径 |
| `--train_size` | float | 1000.0 | 训练样本数量（千为单位，-1表示全部） |
| `--batch_size` | int | 128 | 训练批次大小 |
| `--epochs` | int | 5 | 训练轮数 |
| `--lr` | float | 1e-4 | 学习率 |
| `--hidden_dim` | int | 256 | 隐藏层维度 |
| `--dropout` | float | 0.0 | Dropout比率 |
| `--seed` | int | 132 | 随机种子 |
| `--noise_std` | float | 0.1 | 高斯噪声标准差 |
| `--synth_samples` | int | 0 | 合成样本数量 |
| `--use_all_pairs` | bool | False | 是否使用所有可能的样本对 |

## 技术原理

### 数据增强方法

我们使用高斯噪声对原始特征向量进行扰动来生成合成样本。具体而言：

1. 随机从原始样本中选择一部分作为基础
2. 生成服从正态分布N(0, noise_std²)的随机噪声
3. 将噪声添加到基础样本上得到合成样本

### 样本配对策略

1. **原始配对模式**：合成样本与原始样本合并后，仍然保持正例与负例一一对应的配对方式
2. **全配对模式**：所有正例（原始+合成）与所有负例（原始+合成）进行全配对，生成更多样的训练样本

### 模型架构

本项目使用简单的全连接网络作为Bradley-Terry奖励模型，输入是特征向量，输出是奖励值。模型的训练目标是使得正例的奖励值大于负例的奖励值。

## 示例

可以参考`train_bt_noise_example.py`脚本中的示例：

1. 使用少量噪声样本和一对一配对
2. 使用更大的噪声和所有可能的样本对
3. 大量合成样本，较小的噪声

## 注意事项

1. 使用全配对模式时，训练样本数量会急剧增加（(n+k)*(n+k)个样本对），可能导致训练时间变长
2. 噪声标准差的选择很重要：太小的噪声可能效果不明显，太大的噪声可能引入过多随机性
3. 建议尝试不同的参数组合找到最适合您数据的配置 