import numpy as np
import torch
import faiss
import umap
import time
import matplotlib.pyplot as plt
import faiss.contrib.torch_utils
from sklearn import manifold, datasets
from torch.distributions import MultivariateNormal
import torch.nn.functional as F

def KNN_dis_search_decrease(target, index, K=50, select=1):
    target_norm = torch.norm(target, p=2, dim=1, keepdim=True)
    normed_target = target / target_norm
    
    distance, output_index = index.search(normed_target, K)
    k_th_distance = distance[:, -1]
    k_th_distance, minD_idx = torch.topk(k_th_distance, select)
    return minD_idx, k_th_distance

def KNN_dis_search_distance(target, index, K=50, num_points=10, length=2000, depth=342):
    target_norm = torch.norm(target, p=2, dim=1, keepdim=True)
    normed_target = target / target_norm
    
    distance, output_index = index.search(normed_target, K)
    k_th_distance = distance[:, -1]
    k_th = k_th_distance.view(length, -1)
    target_new = target.view(length, -1, depth)
    k_th_distance, minD_idx = torch.topk(k_th, num_points, dim=0)
    minD_idx = minD_idx.squeeze()
    point_list = []
    for i in range(minD_idx.shape[1]):
        point_list.append(i*length + minD_idx[:,i])
    return target[torch.cat(point_list)]

def generate_and_visualize_outliers(positive_last_layer, input_index, negative_samples, 
                                  ID_points_num=2, K=20, select=1, cov_mat=0.1, 
                                  sampling_ratio=1.0, pic_nums=10, repeat_times=30, depth=342):
    # 生成outliers
    length = negative_samples.shape[0]
    data_norm = torch.norm(positive_last_layer, p=2, dim=1, keepdim=True)
    normed_data = positive_last_layer / data_norm
    
    rand_ind = np.random.choice(normed_data.shape[0], int(normed_data.shape[0] * sampling_ratio), replace=False)
    index = input_index
    index.add(normed_data[rand_ind])
    
    minD_idx, k_th = KNN_dis_search_decrease(positive_last_layer, index, K, select)
    ID_boundary = positive_last_layer[minD_idx]
    
    negative_sample_list = []
    for i in range(repeat_times):
        select_idx = np.random.choice(select, int(pic_nums), replace=False)
        sample_list = ID_boundary[select_idx]
        mean = sample_list.mean(0)
        var = torch.cov(sample_list.T)
        var = torch.mm(negative_samples, var)
        trans_samples = mean + var
        negative_sample_list.append(trans_samples)
    
    negative_sample_list = torch.cat(negative_sample_list, dim=0)
    generated_outliers = KNN_dis_search_distance(negative_sample_list, index, K, ID_points_num, length, depth)
    
    # 使用UMAP进行降维可视化
    reducer = umap.UMAP(random_state=42)
    
    # 将数据转换为CPU上的numpy数组
    positive_np = positive_last_layer.cpu().numpy()
    outliers_np = generated_outliers.cpu().numpy()
    
    # 合并数据进行降维
    combined_data = np.vstack([positive_np, outliers_np])
    embedded_data = reducer.fit_transform(combined_data)
    
    # 分离降维后的正样本和outlier数据
    n_positive = positive_np.shape[0]
    embedded_positive = embedded_data[:n_positive]
    embedded_outliers = embedded_data[n_positive:]
    
    # 可视化
    plt.figure(figsize=(10, 8))
    plt.scatter(embedded_positive[:, 0], embedded_positive[:, 1], 
               c='blue', label='Positive Samples', alpha=0.6)
    plt.scatter(embedded_outliers[:, 0], embedded_outliers[:, 1], 
               c='red', label='Generated Outliers', alpha=0.6)
    plt.title('Visualization of Positive Samples and Generated Outliers')
    plt.legend()
    plt.grid(True)
    plt.savefig('outliers_visualization.png')
    plt.close()
    
    index.reset()
    return generated_outliers

# 使用示例
if __name__ == "__main__":
    # 假设我们有以下输入数据
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 创建示例数据
    positive_last_layer = torch.randn(1000, 342).to(device)  # 1000个正样本，每个342维
    negative_samples = torch.randn(2000, 342).to(device)     # 2000个负样本，每个342维
    
    # 创建Faiss索引
    dimension = 342
    index = faiss.IndexFlatL2(dimension)
    
    # 生成并可视化outliers
    outliers = generate_and_visualize_outliers(
        positive_last_layer=positive_last_layer,
        input_index=index,
        negative_samples=negative_samples,
        ID_points_num=2,
        K=20,
        select=1,
        cov_mat=0.1,
        sampling_ratio=1.0,
        pic_nums=10,
        repeat_times=30,
        depth=342
    )