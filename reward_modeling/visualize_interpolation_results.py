import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import re

def read_results_file(file_path):
    """读取结果文件并提取准确率和AUROC"""
    with open(file_path, 'r') as f:
        content = f.read()
    
    accuracy_match = re.search(r'奖励模型成对比较准确率: ([\d\.]+)', content)
    auroc_match = re.search(r'奖励模型AUROC: ([\d\.]+)', content)
    
    accuracy = float(accuracy_match.group(1)) if accuracy_match else None
    auroc = float(auroc_match.group(1)) if auroc_match else None
    
    return accuracy, auroc

def visualize_results(results_dir, output_dir="interpolation_comparison"):
    """可视化不同alpha值的结果比较"""
    os.makedirs(output_dir, exist_ok=True)
    
    # 收集所有结果
    alphas = []
    accuracies = []
    aurocs = []
    
    # 查找所有结果文件
    for file_name in os.listdir(results_dir):
        if file_name.startswith("results_alpha_") and file_name.endswith(".txt"):
            alpha_match = re.search(r'results_alpha_([\d\.]+)\.txt', file_name)
            if alpha_match:
                alpha = float(alpha_match.group(1))
                file_path = os.path.join(results_dir, file_name)
                accuracy, auroc = read_results_file(file_path)
                
                if accuracy is not None and auroc is not None:
                    alphas.append(alpha)
                    accuracies.append(accuracy)
                    aurocs.append(auroc)
    
    # 创建数据框
    results_df = pd.DataFrame({
        'Alpha': alphas,
        '准确率': accuracies,
        'AUROC': aurocs
    })
    
    # 按alpha排序
    results_df = results_df.sort_values('Alpha')
    
    # 绘制准确率和AUROC随alpha变化的曲线
    plt.figure(figsize=(12, 6))
    
    plt.subplot(1, 2, 1)
    sns.lineplot(x='Alpha', y='准确率', data=results_df, marker='o', linewidth=2)
    plt.title('准确率随插值系数(Alpha)的变化', fontsize=14)
    plt.xlabel('插值系数(Alpha)', fontsize=12)
    plt.ylabel('准确率', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    
    plt.subplot(1, 2, 2)
    sns.lineplot(x='Alpha', y='AUROC', data=results_df, marker='o', linewidth=2)
    plt.title('AUROC随插值系数(Alpha)的变化', fontsize=14)
    plt.xlabel('插值系数(Alpha)', fontsize=12)
    plt.ylabel('AUROC', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'alpha_performance_curves.png'), dpi=300)
    
    # 创建表格可视化
    plt.figure(figsize=(10, 6))
    ax = plt.subplot(111, frame_on=False)
    ax.xaxis.set_visible(False)
    ax.yaxis.set_visible(False)
    
    # 创建表格
    table_data = [
        ['插值系数(Alpha)', '准确率', 'AUROC']
    ]
    for _, row in results_df.iterrows():
        table_data.append([f"{row['Alpha']:.2f}", f"{row['准确率']:.4f}", f"{row['AUROC']:.4f}"])
    
    table = plt.table(cellText=table_data, 
                      colWidths=[0.3, 0.3, 0.3],
                      cellLoc='center',
                      loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1, 2)
    
    plt.title('不同插值系数(Alpha)的性能比较', fontsize=16, y=0.8)
    plt.savefig(os.path.join(output_dir, 'alpha_performance_table.png'), dpi=300, bbox_inches='tight')
    
    # 保存结果到CSV文件
    results_df.to_csv(os.path.join(output_dir, 'alpha_performance_results.csv'), index=False)
    
    # 创建柱状图比较
    plt.figure(figsize=(14, 7))
    
    # 准确率柱状图
    plt.subplot(1, 2, 1)
    sns.barplot(x='Alpha', y='准确率', data=results_df, palette='Blues_d')
    plt.title('不同Alpha值的准确率比较', fontsize=14)
    plt.xlabel('插值系数(Alpha)', fontsize=12)
    plt.ylabel('准确率', fontsize=12)
    
    # 在柱子上方显示具体数值
    for i, v in enumerate(results_df['准确率']):
        plt.text(i, v + 0.005, f"{v:.4f}", ha='center', fontsize=10)
    
    # AUROC柱状图
    plt.subplot(1, 2, 2)
    sns.barplot(x='Alpha', y='AUROC', data=results_df, palette='Reds_d')
    plt.title('不同Alpha值的AUROC比较', fontsize=14)
    plt.xlabel('插值系数(Alpha)', fontsize=12)
    plt.ylabel('AUROC', fontsize=12)
    
    # 在柱子上方显示具体数值
    for i, v in enumerate(results_df['AUROC']):
        plt.text(i, v + 0.005, f"{v:.4f}", ha='center', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'alpha_performance_bars.png'), dpi=300)
    
    print(f"可视化结果已保存到 {output_dir} 目录")

def main():
    results_dir = "interpolation_results_summary"
    visualize_results(results_dir)

if __name__ == "__main__":
    main() 