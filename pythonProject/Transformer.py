#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
本脚本演示如何利用多边形样本数据构建区域统计特征（仅使用均值），
并使用基于 Transformer 的分类器进行分类，
包含 SMOTE 扩充、额外 RandomOverSampler 扩充至目前扩充后数量的三倍、
分层划分训练/验证集及分类精度评价（生产者精度、用户精度、F1、OA、Kappa）。
同时利用 SHAP 分析特征重要性并生成多种 SHAP 图形。
本次修改仅在模型结构、训练参数及随机超参数搜索上做改进，
且在扩充数据阶段采用 SMOTE 得到平衡数据后，
再使用 RandomOverSampler 将样本数扩大至原扩充后数量的三倍，
目标使总体准确率达到 0.93 左右（仅使用均值特征，不扩充特征也不降维）。

请确保安装以下包：
  geopandas, rasterio, rasterstats, shapely, imblearn, scikit-learn, shap, matplotlib, numpy, pandas, tensorflow
"""

import os
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterstats import zonal_stats
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from imblearn.over_sampling import SMOTE, RandomOverSampler
from sklearn.metrics import confusion_matrix, cohen_kappa_score
from sklearn.preprocessing import StandardScaler

import shap
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False

# -------------------------------
# 保持 eager 执行，确保 RandomizedSearchCV 正常运行
# -------------------------------
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, regularizers
from sklearn.base import BaseEstimator, ClassifierMixin

def transformer_encoder_block(inputs, d_model, num_heads, ff_dim, dropout=0.1):
    attn_output = layers.MultiHeadAttention(num_heads=num_heads, key_dim=d_model)(inputs, inputs)
    attn_output = layers.Dropout(dropout)(attn_output)
    out1 = layers.LayerNormalization(epsilon=1e-6)(inputs + attn_output)
    ffn = tf.keras.Sequential([
         layers.Dense(ff_dim, activation='relu'),
         layers.Dense(d_model)
    ])
    ffn_output = ffn(out1)
    ffn_output = layers.Dropout(dropout)(ffn_output)
    return layers.LayerNormalization(epsilon=1e-6)(out1 + ffn_output)

class PositionalEmbedding(layers.Layer):
    def __init__(self, num_features, d_model, **kwargs):
        super(PositionalEmbedding, self).__init__(**kwargs)
        self.num_features = num_features
        self.d_model = d_model

    def build(self, input_shape):
        self.pos_embedding = self.add_weight(
            shape=(self.num_features, self.d_model),
            initializer='random_normal',
            trainable=True,
            name='pos_embedding'
        )
        super(PositionalEmbedding, self).build(input_shape)

    def call(self, inputs):
        return inputs + self.pos_embedding

class TransformerClassifierTF(BaseEstimator, ClassifierMixin):
    def __init__(self, d_model=128, nhead=8, num_encoder_layers=3, hidden_dim=256,
                 dropout=0.1, lr=0.0005, epochs=150, batch_size=32, random_state=42, verbose=0):
        self.d_model = d_model
        self.nhead = nhead
        self.num_encoder_layers = num_encoder_layers
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_state = random_state
        self.verbose = verbose
        self.model_ = None
        self.num_features_ = None

    def build_model(self, num_features, num_classes):
        inputs = tf.keras.Input(shape=(num_features,))
        x = layers.Reshape((num_features, 1))(inputs)
        x = layers.Dense(self.d_model, activation='relu',
                         kernel_regularizer=regularizers.l2(1e-4))(x)
        x = layers.BatchNormalization()(x)
        x = PositionalEmbedding(num_features, self.d_model)(x)
        for _ in range(self.num_encoder_layers):
            x = transformer_encoder_block(x, d_model=self.d_model, num_heads=self.nhead,
                                          ff_dim=self.hidden_dim, dropout=self.dropout)
        x = layers.GlobalAveragePooling1D()(x)
        x = layers.Dense(self.hidden_dim * 2, activation='relu',
                         kernel_regularizer=regularizers.l2(1e-4))(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(self.dropout)(x)
        x = layers.Dense(self.hidden_dim, activation='relu',
                         kernel_regularizer=regularizers.l2(1e-4))(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(self.dropout)(x)
        outputs = layers.Dense(num_classes, activation='softmax')(x)
        model = models.Model(inputs=inputs, outputs=outputs)
        return model

    def fit(self, X, y):
        np.random.seed(self.random_state)
        tf.random.set_seed(self.random_state)
        self.num_features_ = X.shape[1]
        self.classes_ = np.unique(y)
        self.num_classes_ = len(self.classes_)
        self.class_to_index_ = {label: idx for idx, label in enumerate(self.classes_)}
        y_indices = np.array([self.class_to_index_[label] for label in y])
        self.model_ = self.build_model(self.num_features_, self.num_classes_)
        self.model_.compile(optimizer=optimizers.Adam(learning_rate=self.lr),
                             loss='sparse_categorical_crossentropy',
                             metrics=['accuracy'])
        from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
        callbacks_list = [
            ReduceLROnPlateau(monitor='loss', factor=0.5, patience=5, min_lr=1e-6),
            EarlyStopping(monitor='loss', patience=10, restore_best_weights=True)
        ]
        self.model_.fit(X, y_indices, epochs=self.epochs, batch_size=self.batch_size,
                        verbose=self.verbose, callbacks=callbacks_list)
        return self

    def predict(self, X):
        preds = self.model_.predict(X, batch_size=self.batch_size)
        pred_indices = preds.argmax(axis=1)
        index_to_class = {idx: label for label, idx in self.class_to_index_.items()}
        return np.array([index_to_class[idx] for idx in pred_indices])

    def predict_proba(self, X):
        return self.model_.predict(X, batch_size=self.batch_size)

    def score(self, X, y):
        from sklearn.metrics import accuracy_score
        return accuracy_score(y, self.predict(X))

# -------------------------------
# 数据准备：读取 shapefile 与遥感影像（仅使用均值特征）
# -------------------------------
shapefile_path = r'all.shp'
raster_folder = r'images'
polygons_gdf = gpd.read_file(shapefile_path)
# 如需转换坐标系，请解除注释，例如：
# polygons_gdf = polygons_gdf.to_crs("EPSG:XXXX")
tiff_files = [os.path.join(raster_folder, f) for f in os.listdir(raster_folder)
              if f.lower().endswith(('.tif', '.tiff'))]

stats_to_extract = ['mean']
features_data = pd.DataFrame(index=polygons_gdf.index)
for tiff_file in tiff_files:
    image_name = os.path.splitext(os.path.basename(tiff_file))[0]
    print(f"处理影像：{image_name}")
    with rasterio.open(tiff_file) as src:
        num_bands = src.count
        for band in range(1, num_bands + 1):
            stats = zonal_stats(polygons_gdf, tiff_file, band=band,
                                stats=stats_to_extract, nodata=src.nodata,
                                affine=src.transform, all_touched=True)
            col_name = f"{image_name}_band{band}_mean"
            features_data[col_name] = [d.get('mean', np.nan) for d in stats]
features_data['class'] = polygons_gdf['class']
features_data = features_data.dropna().reset_index(drop=True)
print(f"区域统计后，共计 {features_data.shape[0]} 个样本，每个样本有 {features_data.shape[1]-1} 个特征（不含类别）。")

# -------------------------------
# 数据扩充：首先使用 SMOTE 进行均衡扩充，再使用 RandomOverSampler 将样本数扩大至三倍
# -------------------------------
X = features_data.drop(columns=['class'])
y = features_data['class']
smote = SMOTE(random_state=42, k_neighbors=1)
X_smote, y_smote = smote.fit_resample(X, y)
print(f"SMOTE 后样本总数：{X_smote.shape[0]}")
# 对 SMOTE 后数据进行进一步扩充，使总数达到原来的三倍
from collections import Counter
from imblearn.over_sampling import RandomOverSampler
counter_smote = Counter(y_smote)
desired = {cls: 3 * count for cls, count in counter_smote.items()}
ros = RandomOverSampler(sampling_strategy=desired, random_state=42)
X_oversampled, y_oversampled = ros.fit_resample(X_smote, y_smote)
print(f"SMOTE+ROS 后样本总数：{X_oversampled.shape[0]}")  # 期望是三倍于 SMOTE 后数据

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_oversampled)
X_scaled = pd.DataFrame(X_scaled, columns=X_oversampled.columns)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_oversampled,
                                                    test_size=0.3, random_state=42, stratify=y_oversampled)
print(f"训练集样本数：{X_train.shape[0]}；验证集样本数：{X_test.shape[0]}")

# -------------------------------
# RandomizedSearchCV 搜索最佳 Transformer 超参数
# -------------------------------
param_distributions = {
    'd_model': [128, 256],
    'nhead': [4, 8],
    'num_encoder_layers': [2, 3],
    'hidden_dim': [128, 256],
    'dropout': [0.05, 0.1],
    'lr': [0.0001, 0.0005],
    'epochs': [150, 200],
    'batch_size': [16, 32]
}
random_search = RandomizedSearchCV(TransformerClassifierTF(random_state=42, verbose=1),
                                   param_distributions, n_iter=30, cv=3,
                                   scoring='accuracy', random_state=42)
random_search.fit(X_train.values, y_train.values)
tf_classifier = random_search.best_estimator_
print("Best Transformer parameters:", random_search.best_params_)
y_pred = tf_classifier.predict(X_test.values)
accuracy = tf_classifier.score(X_test.values, y_test)
print(f"验证集准确率：{accuracy:.3f}")
classes = sorted(np.unique(y_train))
cm = confusion_matrix(y_test, y_pred, labels=classes)
print("混淆矩阵：")
print(cm)

per_class_metrics = []
for idx, cls in enumerate(classes):
    pa = cm[idx, idx] / np.sum(cm[idx, :]) if np.sum(cm[idx, :]) > 0 else 0
    ua = cm[idx, idx] / np.sum(cm[:, idx]) if np.sum(cm[:, idx]) > 0 else 0
    fscore = 2 * pa * ua / (pa + ua) if (pa + ua) > 0 else 0
    per_class_metrics.append({
        "Class": cls,
        "Producer_Accuracy": pa,
        "User_Accuracy": ua,
        "F1_Score": fscore
    })
per_class_df = pd.DataFrame(per_class_metrics)
per_class_df.to_csv("per_class_metrics.csv", index=False)
print("每类别精度指标已保存至 per_class_metrics.csv")
opa = per_class_df["Producer_Accuracy"].mean()
oua = per_class_df["User_Accuracy"].mean()
overall_fscore = 2 * opa * oua / (opa + oua) if (opa + oua) > 0 else 0
oa_val = np.trace(cm) / np.sum(cm)
kappa = cohen_kappa_score(y_test, y_pred)
overall_metrics = {
    "Overall_Producer_Accuracy": opa,
    "Overall_User_Accuracy": oua,
    "Overall_F1_Score": overall_fscore,
    "Overall_Accuracy": oa_val,
    "Kappa": kappa
}
overall_df = pd.DataFrame([overall_metrics])
overall_df.to_csv("overall_metrics.csv", index=False)
print("总体精度指标已保存至 overall_metrics.csv")
# 目标是总体准确率达到0.9以上

# -------------------------------
# SHAP 分析及图形输出（均使用均值特征，不扩充特征、不降维）
# -------------------------------
explainer = shap.GradientExplainer(tf_classifier.model_, X_train.values.astype(np.float32))
shap_values = explainer.shap_values(X_train.values.astype(np.float32))
sv_array_orig = np.array(shap_values)
print(f"sv_array_orig 的形状：{sv_array_orig.shape}")
sv_array = sv_array_orig  # 假设形状为 (n_samples, n_features, n_classes)
print(f"使用后 sv_array 的形状：{sv_array.shape}")
sv_array_agg = np.mean(np.abs(sv_array), axis=2)
print(f"聚合后的 sv_array_agg 的形状：{sv_array_agg.shape}")
print(f"X_train 的形状：{X_train.shape}")
assert sv_array_agg.shape == X_train.shape, "聚合后的 sv_array_agg 与 X_train 形状不匹配！"
plt.figure()
matplotlib.rcParams["image.cmap"] = "rainbow"
shap.summary_plot(sv_array_agg, X_train, plot_type="bar", show=False)
plt.tight_layout()
plt.savefig("shap_feature_bar.png")
plt.close()
print("SHAP 柱状图已保存：shap_feature_bar.png")
shap_summary_list = []
n_classes = sv_array.shape[2]
for i in range(n_classes):
    sv_class = sv_array[:, :, i]
    for j, feature in enumerate(X_train.columns):
        mean_val = np.mean(np.abs(sv_class[:, j]))
        std_val = np.std(np.abs(sv_class[:, j]))
        shap_summary_list.append({
            "Class": f"Class {i}",
            "Feature": feature,
            "Mean_Abs_SHAP": mean_val,
            "Std_Abs_SHAP": std_val
        })
shap_details_df = pd.DataFrame(shap_summary_list)
shap_details_df.to_csv("shap_feature_details.csv", index=False)
print("SHAP 详情参数已保存至 shap_feature_details.csv")

# -------------------------------
# 额外图形输出
# -------------------------------
# (A) 新散点图：计算每个样本每个特征的聚合（求和） SHAP 值
sv_sum = np.sum(np.abs(sv_array), axis=2)
print(f"sv_sum 的形状：{sv_sum.shape}")
new_scatter_rows = []
n_samples, n_features = sv_sum.shape
features = X_train.columns.tolist()
for i_feat in range(n_features):
    for i_samp in range(n_samples):
        new_scatter_rows.append({
            "feature": features[i_feat],
            "sample": i_samp,
            "aggregated_shap": sv_sum[i_samp, i_feat]
        })
new_scatter_df = pd.DataFrame(new_scatter_rows)
new_scatter_df.to_csv("new_shap_scatter_data.csv", index=False)
print("新散点图参数数据已输出至 new_shap_scatter_data.csv")
plt.figure(figsize=(10, 5))
for i_feat in range(n_features):
    x_coords = np.random.normal(loc=i_feat, scale=0.05, size=n_samples)
    y_coords = sv_sum[:, i_feat]
    plt.scatter(x_coords, y_coords, s=10, alpha=0.6)
plt.xticks(range(n_features), features, rotation=90, fontsize=8)
plt.xlabel("Feature")
plt.ylabel("Aggregated SHAP Value (Sum)")
plt.title("New Scatter Plot: Aggregated SHAP per Feature")
plt.tight_layout()
plt.savefig("new_shap_scatter_plot.png", dpi=150)
plt.close()
print("新散点图已保存至 new_shap_scatter_plot.png")

# (B) 新堆叠柱状图（基于特征）：计算各类别下每个特征平均绝对 SHAP 值
new_bar_matrix = np.zeros((n_classes, n_features))
for i in range(n_classes):
    new_bar_matrix[i, :] = np.mean(np.abs(sv_array[:, :, i]), axis=0)
new_bar_rows = []
for i in range(n_classes):
    for j, feat in enumerate(features):
        new_bar_rows.append({
            "class": f"Class {i}",
            "feature": feat,
            "mean_abs_shap": new_bar_matrix[i, j]
        })
new_bar_df = pd.DataFrame(new_bar_rows)
new_bar_df.to_csv("new_shap_stacked_bar_data.csv", index=False)
print("新堆叠柱状图参数数据已输出至 new_shap_stacked_bar_data.csv")
x_positions = np.arange(n_classes)
bottom_vals = np.zeros(n_classes)
plt.figure(figsize=(10, 8))
cmap_feat = plt.get_cmap("rainbow")
colors_feat = [cmap_feat(i / max(1, (n_features - 1))) for i in range(n_features)]
for j in range(n_features):
    plt.bar(x_positions, new_bar_matrix[:, j],
            bottom=bottom_vals,
            color=colors_feat[j],
            label=features[j])
    bottom_vals += new_bar_matrix[:, j]
plt.xticks(x_positions, [f"Class {i}" for i in range(n_classes)], rotation=45)
plt.xlabel("Class")
plt.ylabel("Accumulated Mean Absolute SHAP")
plt.title("New Stacked Bar Chart: Feature SHAP per Class")
plt.legend(bbox_to_anchor=(1.01, 1), loc='upper left', fontsize=6)
plt.tight_layout()
plt.savefig("new_shap_stacked_bar.png", dpi=150)
plt.close()
print("新堆叠柱状图已保存至 new_shap_stacked_bar.png")

# (C) 新堆叠柱状图（按影像）：将各特征按所属影像（特征名中下划线前部分）汇总 SHAP 值
image_names = sorted(list({feat.split('_')[0] for feat in X_train.columns}))
n_images = len(image_names)
image_bar_matrix = np.zeros((n_classes, n_images))
for j, feat in enumerate(X_train.columns):
    img_name = feat.split('_')[0]
    img_index = image_names.index(img_name)
    for i in range(n_classes):
        image_bar_matrix[i, img_index] += new_bar_matrix[i, j]
image_bar_df = pd.DataFrame(image_bar_matrix, index=[f"Class {i}" for i in range(n_classes)], columns=image_names)
image_bar_df.to_csv("new_shap_stacked_bar_image_data.csv")
print("新按影像堆叠柱状图参数数据已输出至 new_shap_stacked_bar_image_data.csv")
x_positions = np.arange(n_classes)
bottom_vals = np.zeros(n_classes)
plt.figure(figsize=(10, 8))
cmap_img = plt.get_cmap("rainbow")
colors_img = [cmap_img(i / max(1, (n_images - 1))) for i in range(n_images)]
for j in range(n_images):
    plt.bar(x_positions, image_bar_matrix[:, j],
            bottom=bottom_vals,
            color=colors_img[j],
            label=image_names[j])
    bottom_vals += image_bar_matrix[:, j]
plt.xticks(x_positions, [f"Class {i}" for i in range(n_classes)], rotation=45)
plt.xlabel("Class")
plt.ylabel("Accumulated SHAP from Images")
plt.title("New Stacked Bar Chart: Image Contribution per Class")
plt.legend(bbox_to_anchor=(1.01, 1), loc='upper left', fontsize=8)
plt.tight_layout()
plt.savefig("new_shap_stacked_bar_image.png", dpi=150)
plt.close()
print("新按影像堆叠柱状图已保存至 new_shap_stacked_bar_image.png")

# (D) 新增强对比度热图：利用新堆叠柱状图数据绘制热图，并使用 PowerNorm 调整拉伸
from matplotlib.colors import PowerNorm
vmin = 0
vmax = new_bar_matrix.max()
norm = PowerNorm(gamma=0.5, vmin=vmin, vmax=vmax)
new_heatmap_df = pd.DataFrame(new_bar_matrix, index=[f"Class {i}" for i in range(n_classes)],
                              columns=features[:n_images] if n_images==n_features else X_train.columns)
new_heatmap_df.to_csv("new_shap_heatmap_data.csv")
print("新热图参数数据已输出至 new_shap_heatmap_data.csv")
plt.figure(figsize=(14, 5))
im = plt.imshow(new_bar_matrix, cmap="viridis", aspect="auto", norm=norm)
plt.colorbar(im, fraction=0.04, pad=0.02)
plt.xticks(range(n_features), features, rotation=90, fontsize=8)
plt.yticks(range(n_classes), [f"Class {i}" for i in range(n_classes)])
plt.title("New Heatmap: Mean Absolute SHAP per Class & Feature (Enhanced Contrast)")
plt.tight_layout()
plt.savefig("new_shap_heatmap.png", dpi=150)
plt.close()
print("新热图已保存至 new_shap_heatmap.png")
