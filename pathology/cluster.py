import numpy as np


from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score, davies_bouldin_score
import matplotlib.pyplot as plt
from tqdm import tqdm

import os
from datetime import datetime


class FeatureClusterAnalyzer:
    """特征聚类分析器"""

    def __init__(self, random_state=42):
        self.random_state = random_state
        self.pca_model = None
        self.umap_model = None
        self.kmeans_model = None
        self.n_clusters = None
        self.features_pca = None
        self.features_umap = None

    def load_all_data(self, data_path):
        """
        加载包含patches、features和其他数据的npz文件

        参数:
            data_path: npz文件路径

        返回:
            patches: patch图像数组
            features: 特征数组
            metadata: 其他元数据
        """
        print(f"Loading data from {data_path}...")
        data = np.load(data_path, allow_pickle=True)

        # 提取数据
        patches = data['patches'] if 'patches' in data else None
        features = data['features'] if 'features' in data else None

        if features is None:
            # 尝试查找特征
            for key in data.files:
                if 'feature' in key.lower():
                    features = data[key]
                    break

        if features is None:
            raise ValueError("Cannot find features in the file")

        print(f"✓ Loaded patches shape: {patches.shape if patches is not None else 'None'}")
        print(f"✓ Loaded features shape: {features.shape}")

        # 获取其他元数据
        metadata = {}
        for key in data.files:
            if key not in ['patches', 'features']:
                metadata[key] = data[key]

        return patches, features, metadata

    def dimensionality_reduction(self, features, method='tsne', n_components=2):
        """
        降维处理

        参数:
            features: 原始特征
            method: 降维方法 ('pca', 'umap', 'tsne')
            n_components: 目标维度
        """
        print(f"Performing {method.upper()} dimensionality reduction...")

        if method == 'pca':
            # PCA降维
            self.pca_model = PCA(n_components=min(50, features.shape[1], features.shape[0]),
                                 random_state=self.random_state)
            reduced_features = self.pca_model.fit_transform(features)
            print(f"  Explained variance ratio: {self.pca_model.explained_variance_ratio_.sum():.3f}")

        elif method == 'umap':
            # UMAP降维
            n_neighbors = min(15, features.shape[0] - 1)
            min_dist = 0.1

            if features.shape[1] > 50:
                # 如果特征维度太高，先进行PCA
                print("  Performing PCA before UMAP...")
                pca_pre = PCA(n_components=min(50, *features.shape),
                              random_state=self.random_state)
                features_pca = pca_pre.fit_transform(features)
                print(f"  PCA explained variance: {pca_pre.explained_variance_ratio_.sum():.3f}")
            else:
                features_pca = features

            import umap
            self.umap_model = umap.UMAP(
                n_components=n_components,
                n_neighbors=n_neighbors,
                min_dist=min_dist,
                metric='euclidean',
                random_state=self.random_state,
                verbose=False
            )
            reduced_features = self.umap_model.fit_transform(features_pca)
            self.features_umap = reduced_features

        elif method == 'tsne':
            # t-SNE降维
            perplexity = min(30, features.shape[0] - 1)

            if features.shape[1] > 50:
                # 先进行PCA
                pca_pre = PCA(n_components=min(50, *features.shape),
                              random_state=self.random_state)
                features_pca = pca_pre.fit_transform(features)
            else:
                features_pca = features
            print("确定是TSNE方式")
            tsne = TSNE(n_components=n_components,
                        perplexity=perplexity,
                        random_state=self.random_state,
                        verbose=0)
            reduced_features = tsne.fit_transform(features_pca)


        else:
            raise ValueError(f"Unknown method: {method}")

        print(f"✓ Reduced features shape: {reduced_features.shape}")
        return reduced_features

    def find_optimal_clusters(self, features, max_clusters=20, method='silhouette'):
        """
        寻找最优聚类数量

        参数:
            features: 特征（可以是降维后的）
            max_clusters: 最大聚类数量
            method: 评估方法 ('silhouette', 'davies_bouldin', 'elbow')
        """
        print(f"Finding optimal number of clusters (max={max_clusters})...")

        n_samples = features.shape[0]
        max_clusters = min(max_clusters, n_samples - 1)

        cluster_range = range(2, max_clusters + 1)
        scores = []
        models = []

        for n_clusters in tqdm(cluster_range, desc="Testing cluster numbers"):
            kmeans = KMeans(n_clusters=n_clusters,
                            random_state=self.random_state,
                            n_init=10,
                            max_iter=300)
            labels = kmeans.fit_predict(features)
            models.append(kmeans)

            if method == 'silhouette':
                if len(np.unique(labels)) > 1:
                    score = silhouette_score(features, labels)
                    scores.append(score)
                else:
                    scores.append(-1)

            elif method == 'davies_bouldin':
                if len(np.unique(labels)) > 1:
                    score = -davies_bouldin_score(features, labels)  # 取负值，因为DBI越小越好
                    scores.append(score)
                else:
                    scores.append(float('inf'))

            elif method == 'elbow':
                scores.append(kmeans.inertia_)

        # 找到最优聚类数量
        if method in ['silhouette', 'davies_bouldin']:
            best_idx = np.argmax(scores)
        else:  # elbow method
            # 计算二阶差分找到拐点
            scores_array = np.array(scores)
            diff = np.diff(scores_array)
            diff2 = np.diff(diff)
            if len(diff2) > 0:
                best_idx = np.argmax(np.abs(diff2)) + 2
            else:
                best_idx = 2

        self.n_clusters = cluster_range[best_idx]
        self.kmeans_model = models[best_idx]

        # 可视化聚类评估
        self._plot_cluster_evaluation(cluster_range, scores, method)

        print(f"✓ Optimal number of clusters: {self.n_clusters}")
        return self.n_clusters

    def _plot_cluster_evaluation(self, cluster_range, scores, method):
        """绘制聚类评估图"""
        plt.figure(figsize=(12, 5))

        if method == 'silhouette':
            plt.plot(cluster_range, scores, 'bo-', linewidth=2, markersize=8)
            plt.xlabel('Number of Clusters', fontsize=12)
            plt.ylabel('Silhouette Score', fontsize=12)
            plt.title('Silhouette Score for Different Cluster Numbers', fontsize=14, fontweight='bold')
            plt.axvline(x=self.n_clusters, color='r', linestyle='--', linewidth=2,
                        label=f'Optimal: {self.n_clusters} clusters')

        elif method == 'davies_bouldin':
            plt.plot(cluster_range, [-s for s in scores], 'go-', linewidth=2, markersize=8)
            plt.xlabel('Number of Clusters', fontsize=12)
            plt.ylabel('Davies-Bouldin Index (inverted)', fontsize=12)
            plt.title('Davies-Bouldin Index for Different Cluster Numbers', fontsize=14, fontweight='bold')
            plt.axvline(x=self.n_clusters, color='r', linestyle='--', linewidth=2,
                        label=f'Optimal: {self.n_clusters} clusters')

        else:  # elbow method
            plt.plot(cluster_range, scores, 'mo-', linewidth=2, markersize=8)
            plt.xlabel('Number of Clusters', fontsize=12)
            plt.ylabel('Inertia', fontsize=12)
            plt.title('Elbow Method for Optimal Clusters', fontsize=14, fontweight='bold')
            plt.axvline(x=self.n_clusters, color='r', linestyle='--', linewidth=2,
                        label=f'Optimal: {self.n_clusters} clusters')

        plt.legend(fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.xticks(cluster_range)
        plt.tight_layout()
        plt.savefig('cluster_evaluation.png', dpi=150, bbox_inches='tight')
        plt.show()

    def cluster_features(self, features, n_clusters=None):
        """聚类特征"""
        if n_clusters is None:
            n_clusters = self.n_clusters

        print(f"Clustering features into {n_clusters} clusters...")

        if self.kmeans_model is None or self.kmeans_model.n_clusters != n_clusters:
            self.kmeans_model = KMeans(n_clusters=n_clusters,
                                       random_state=self.random_state,
                                       n_init=10,
                                       max_iter=300)

        labels = self.kmeans_model.fit_predict(features)

        # 统计聚类分布
        unique, counts = np.unique(labels, return_counts=True)
        print("\nCluster distribution:")
        for label, count in zip(unique, counts):
            percentage = count / len(labels) * 100
            print(f"  Cluster {label}: {count} samples ({percentage:.1f}%)")

        return labels

    def visualize_clusters(self, features_2d, labels, title='Cluster Visualization'):
        """可视化聚类结果"""
        unique_labels = np.unique(labels)
        n_clusters = len(unique_labels)

        # 创建颜色映射
        cmap = plt.cm.tab20
        colors = cmap(np.linspace(0, 1, n_clusters))
        label_to_color = {label: colors[i] for i, label in enumerate(unique_labels)}
        point_colors = [label_to_color[label] for label in labels]

        # 创建可视化
        fig, axes = plt.subplots(1, 2, figsize=(16, 7))

        # 左图：聚类散点图
        scatter = axes[0].scatter(features_2d[:, 0], features_2d[:, 1],
                                  c=point_colors, s=20, alpha=0.7,
                                  edgecolors='black', linewidths=0.3)
        axes[0].set_title(f'{title} - {len(labels)} samples', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Component 1', fontsize=12)
        axes[0].set_ylabel('Component 2', fontsize=12)
        axes[0].grid(True, alpha=0.3)

        # 添加聚类中心（如果是KMeans）
        if hasattr(self.kmeans_model, 'cluster_centers_') and features_2d.shape[1] == 2:
            centers = self.kmeans_model.cluster_centers_
            axes[0].scatter(centers[:, 0], centers[:, 1],
                            c='red', s=300, marker='X', label='Cluster Centers',
                            edgecolors='black', linewidths=2)
            axes[0].legend()

        # 右图：聚类分布饼图
        cluster_counts = {}
        for label in labels:
            cluster_counts[label] = cluster_counts.get(label, 0) + 1

        clusters_sorted = sorted(cluster_counts.items())
        sizes = [count for _, count in clusters_sorted]
        colors_pie = [label_to_color[label] for label, _ in clusters_sorted]
        labels_pie = [f'Cluster {label}' for label, _ in clusters_sorted]

        wedges, texts, autotexts = axes[1].pie(sizes, labels=labels_pie, colors=colors_pie,
                                               autopct='%1.1f%%', startangle=90)

        # 美化饼图文本
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('bold')
            autotext.set_fontsize(10)

        axes[1].set_title('Cluster Distribution', fontsize=14, fontweight='bold')

        plt.suptitle(f'Cluster Analysis: {n_clusters} Clusters Identified',
                     fontsize=16, fontweight='bold', y=1.05)
        plt.tight_layout()
        plt.savefig('cluster_visualization.png', dpi=150, bbox_inches='tight')
        plt.show()

    def save_all_results(self, patches, features, features_umap, labels, n_clusters,
                         output_path, additional_data=None):
        """
        保存所有数据：patches、features、umap结果、labels、n_clusters

        参数:
            patches: patch图像数组
            features: 原始特征数组
            features_umap: UMAP降维后的特征
            labels: 聚类标签
            n_clusters: 聚类数量
            output_path: 输出文件路径
            additional_data: 额外数据字典（可选）
        """
        print(f"Saving all results to {output_path}...")

        # 准备保存的数据
        save_dict = {
            'patches': patches,
            'features': features,
            'features_umap': features_umap,
            'labels': labels,
            'n_clusters': n_clusters,
            'patch_shape': patches.shape,
            'feature_shape': features.shape,
            'umap_shape': features_umap.shape,
            'timestamp': str(datetime.now()),
            'n_samples': len(patches),
            'patch_dtype': str(patches.dtype),
            'feature_dtype': str(features.dtype)
        }

        # 添加模型信息
        if self.kmeans_model is not None and hasattr(self.kmeans_model, 'cluster_centers_'):
            save_dict['cluster_centers'] = self.kmeans_model.cluster_centers_

        if self.umap_model is not None:
            # UMAP模型参数
            save_dict['umap_params'] = {
                'n_components': self.umap_model.n_components,
                'n_neighbors': self.umap_model.n_neighbors,
                'min_dist': self.umap_model.min_dist,
                'metric': self.umap_model.metric
            }

        # 添加额外的数据
        if additional_data is not None:
            for key, value in additional_data.items():
                save_dict[key] = value

        # 保存为npz文件
        np.savez_compressed(output_path, **save_dict)

        # 计算并打印文件大小
        patches_size = patches.nbytes / (1024 ** 3)
        features_size = features.nbytes / (1024 ** 3)
        total_size = patches_size + features_size

        print(f"\n✓ All results saved to {output_path}")
        print(f"  Patches shape: {patches.shape} ({patches_size:.2f} GB)")
        print(f"  Features shape: {features.shape} ({features_size:.2f} GB)")
        print(f"  Embedding shape: {features_umap.shape}")
        print(f"  Labels shape: {labels.shape}")
        print(f"  Number of clusters: {n_clusters}")
        print(f"  Total size: {total_size:.2f} GB")

        return output_path


def complete_unsupervised_pipeline(input_data_path, n_clusters=None, output_dir='./results'):
    """
    完整的无监督学习流程

    参数:
        input_data_path: 输入数据文件路径（包含patches和features）
        n_clusters: 指定聚类数量（如果为None，则自动确定）
        output_dir: 输出目录
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    print("=" * 60)
    print("Complete Unsupervised Patch Classification Pipeline")
    print("=" * 60)

    # 步骤1: 加载所有数据
    print("\nStep 1: Loading all data...")
    analyzer = FeatureClusterAnalyzer(random_state=42)
    patches, features, metadata = analyzer.load_all_data(input_data_path)

    # 检查是否成功加载patches
    if patches is None:
        print("Warning: No patches found in the input file")
        print("Proceeding with features only...")

    # 步骤2: t-SNE降维可视化
    print("\nStep 2: Performing t-SNE dimensionality reduction...")
    features_umap = analyzer.dimensionality_reduction(features, method='tsne', n_components=2)

    # 步骤3: 寻找最优聚类数量
    print("\nStep 3: Finding optimal number of clusters...")
    if n_clusters is None:
        n_clusters = analyzer.find_optimal_clusters(features_umap, max_clusters=15, method='silhouette')
    else:
        print(f"Using specified number of clusters: {n_clusters}")
        analyzer.n_clusters = n_clusters

    # 步骤4: 聚类特征
    print("\nStep 4: Clustering features...")
    labels = analyzer.cluster_features(features_umap, n_clusters=n_clusters)

    # 步骤5: 可视化聚类结果
    print("\nStep 5: Visualizing clustering results...")
    analyzer.visualize_clusters(features_umap, labels, title='t-SNE visualization of clusters')

    # 步骤6: 保存所有结果
    print("\nStep 6: Saving all results...")
    if patches is not None:
        # 保存包含patches的所有结果
        results_path = os.path.join(output_dir, f'complete_results_{timestamp}.npz')
        analyzer.save_all_results(
            patches=patches,
            features=features,
            features_umap=features_umap,
            labels=labels,
            n_clusters=n_clusters,
            output_path=results_path,
            additional_data=metadata  # 包含原始元数据
        )
    else:
        # 只保存features和相关结果
        results_path = os.path.join(output_dir, f'feature_results_{timestamp}.npz')
        # 创建虚拟patches数组（如果需要）
        dummy_patches = np.zeros((len(features), 1, 1, 3), dtype=np.uint8)

        analyzer.save_all_results(
            patches=dummy_patches,
            features=features,
            features_umap=features_umap,
            labels=labels,
            n_clusters=n_clusters,
            output_path=results_path,
            additional_data=metadata
        )

    print(f"\n✓ All results saved to {results_path}")

    # 创建结果摘要
    results_summary = {
        'input_file': input_data_path,
        'output_file': results_path,
        'timestamp': timestamp,
        'n_samples': len(features),
        'n_clusters': n_clusters,
        'feature_dim': features.shape[1],
        'umap_dim': features_umap.shape[1],
        'label_distribution': np.bincount(labels).tolist()
    }

    # 保存摘要
    summary_path = os.path.join(output_dir, f'results_summary_{timestamp}.json')
    import json
    with open(summary_path, 'w') as f:
        json.dump(results_summary, f, indent=2)

    print(f"✓ Results summary saved to {summary_path}")

    return results_path, results_summary


def load_complete_results(results_path):
    """
    加载完整的结果文件

    参数:
        results_path: 结果文件路径

    返回:
        data_dict: 包含所有数据的字典
    """
    print(f"Loading complete results from {results_path}...")

    data = np.load(results_path, allow_pickle=True)

    # 提取主要数据
    data_dict = {
        'patches': data['patches'] if 'patches' in data else None,
        'features': data['features'] if 'features' in data else None,
        'features_umap': data['features_umap'] if 'features_umap' in data else None,
        'labels': data['labels'] if 'labels' in data else None,
        'n_clusters': int(data['n_clusters']) if 'n_clusters' in data else None
    }

    # 提取元数据
    metadata = {}
    for key in data.files:
        if key not in ['patches', 'features', 'features_umap', 'labels', 'n_clusters']:
            metadata[key] = data[key]

    data_dict['metadata'] = metadata

    # 打印信息
    print(f"✓ Data loaded successfully")
    if data_dict['patches'] is not None:
        print(f"  Patches shape: {data_dict['patches'].shape}")
    print(f"  Features shape: {data_dict['features'].shape}")
    print(f"  Embedding shape: {data_dict['features_umap'].shape}")
    print(f"  Labels shape: {data_dict['labels'].shape}")
    print(f"  Number of clusters: {data_dict['n_clusters']}")

    return data_dict


def visualize_results_from_file(results_path):
    """
    从结果文件可视化结果
    """
    # 加载数据
    data_dict = load_complete_results(results_path)

    # 可视化
    analyzer = FeatureClusterAnalyzer()
    analyzer.visualize_clusters(
        data_dict['features_umap'],
        data_dict['labels'],
        title=f'Clustering Results ({data_dict["n_clusters"]} clusters)'
    )

    # 如果存在patches，可以显示一些示例
    if data_dict['patches'] is not None and data_dict['patches'].shape[1] > 1:
        print("\nDisplaying sample patches from each cluster...")

        patches = data_dict['patches']
        labels = data_dict['labels']
        n_clusters = data_dict['n_clusters']

        # 选择每个聚类的示例
        n_examples = min(10, patches.shape[0] // n_clusters)
        fig, axes = plt.subplots(n_clusters, n_examples, figsize=(n_examples * 3, n_clusters * 3))

        if n_clusters == 1:
            axes = axes.reshape(1, -1)

        for cluster in range(n_clusters):
            cluster_indices = np.where(labels == cluster)[0]
            if len(cluster_indices) > 0:
                sample_indices = np.random.choice(cluster_indices,
                                                  min(n_examples, len(cluster_indices)),
                                                  replace=False)

                for i, idx in enumerate(sample_indices):
                    if i < n_examples:
                        if n_clusters == 1:
                            ax = axes[i]
                        else:
                            ax = axes[cluster, i]

                        ax.imshow(patches[idx])
                        ax.set_title(f'Cluster {cluster}\nSample {i + 1}')
                        ax.axis('off')

        # plt.suptitle(f'Sample Patches from Each Cluster', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.show()


# 使用示例
