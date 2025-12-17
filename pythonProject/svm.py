#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
本脚本演示如何利用多边形样本数据，
对每个多边形内所有像元进行区域统计（仅计算均值）构建样本特征，
并进行 SVM 分类，包含 SMOTE 扩充、分层划分训练/验证集、超参数调优（利用 GridSearchCV）、
分类精度评价（生产者精度、用户精度、F1、OA、Kappa）；同时利用 SHAP 分析特征重要性，
并将相关指标导出为 CSV 文件。

请确保已安装以下包：
  geopandas, rasterio, rasterstats, shapely, imblearn, scikit-learn, shap, matplotlib, numpy, pandas
"""

import os
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterstats import zonal_stats
import matplotlib.pyplot as plt

# -------------------------------
# 导入 SVM、流水线、标准化、网格搜索、数据划分与 SMOTE
# -------------------------------
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

# 分类精度评价
from sklearn.metrics import confusion_matrix, cohen_kappa_score

# SHAP 分析
import shap

import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体
matplotlib.rcParams['axes.unicode_minus'] = False    # 正常显示负号

# 为避免路径中含有非 ASCII 字符导致 joblib 内部错误，指定一个纯 ASCII 的临时文件夹
os.environ["JOBLIB_TEMP_FOLDER"] = r"C:\tmp"
if not os.path.exists(r"C:\tmp"):
    os.makedirs(r"C:\tmp")

# -------------------------------
# 1. 数据准备：读取多边形样本与影像列表
# -------------------------------
shapefile_path = r'all.shp'
raster_folder = r'images'

polygons_gdf = gpd.read_file(shapefile_path)
# 如需转换坐标系，请解除下面注释并修改 EPSG 代码
# polygons_gdf = polygons_gdf.to_crs("EPSG:XXXX")

tiff_files = [os.path.join(raster_folder, f) for f in os.listdir(raster_folder)
              if f.lower().endswith(('.tif', '.tiff'))]

# -------------------------------
# 2. 利用区域统计提取特征（仅计算均值）
# -------------------------------
features_data = pd.DataFrame(index=polygons_gdf.index)
stats_to_extract = ['mean']

for tiff_file in tiff_files:
    image_name = os.path.splitext(os.path.basename(tiff_file))[0]
    print(f"处理影像：{image_name}")
    with rasterio.open(tiff_file) as src:
        num_bands = src.count
        for band in range(1, num_bands + 1):
            stats = zonal_stats(
                polygons_gdf,
                tiff_file,
                band=band,
                stats=stats_to_extract,
                nodata=src.nodata,
                affine=src.transform,
                all_touched=True
            )
            col_name = f"{image_name}_band{band}_mean"
            features_data[col_name] = [d.get('mean', np.nan) for d in stats]

features_data['class'] = polygons_gdf['class']
features_data = features_data.dropna().reset_index(drop=True)
print(f"区域统计后，共计 {features_data.shape[0]} 个样本，每个样本有 {features_data.shape[1]-1} 个特征（不含类别）。")

# -------------------------------
# 3. SMOTE 扩充、分层划分训练/验证集，并训练 SVM 分类器（含超参数调优）
# -------------------------------
X = features_data.drop(columns=['class'])
y = features_data['class']

smote = SMOTE(random_state=42, k_neighbors=1)
X_smote_array, y_smote = smote.fit_resample(X, y)
X_smote = pd.DataFrame(X_smote_array, columns=X.columns)
print(f"SMOTE 后样本总数：{X_smote.shape[0]}")

X_train, X_test, y_train, y_test = train_test_split(
    X_smote, y_smote, test_size=0.3, random_state=42, stratify=y_smote)
print(f"训练集样本数：{X_train.shape[0]}；验证集样本数：{X_test.shape[0]}")

# 构建数据标准化与 SVM 的流水线
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('svc', SVC(probability=True, random_state=42))
])

# 定义超参数搜索范围
param_grid = {
    'svc__C': [0.1, 1, 10, 100],
    'svc__gamma': ['scale', 'auto', 0.01, 0.1, 1],
    'svc__kernel': ['rbf', 'linear']
}

grid_search = GridSearchCV(pipeline, param_grid, cv=5, n_jobs=-1, scoring='accuracy')
grid_search.fit(X_train, y_train)
print("最佳参数：", grid_search.best_params_)

# 使用最佳参数对应的模型
best_svm = grid_search.best_estimator_
y_pred = best_svm.predict(X_test)
accuracy = best_svm.score(X_test, y_test)
print(f"调参后验证集准确率：{accuracy:.3f}")

classes = sorted(np.unique(y_train))
cm = confusion_matrix(y_test, y_pred, labels=classes)
print("混淆矩阵：")
print(cm)

per_class_metrics = []
for idx_cls, cls in enumerate(classes):
    pa = cm[idx_cls, idx_cls] / np.sum(cm[idx_cls, :]) if np.sum(cm[idx_cls, :]) > 0 else 0
    ua = cm[idx_cls, idx_cls] / np.sum(cm[:, idx_cls]) if np.sum(cm[:, idx_cls]) > 0 else 0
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

# -------------------------------
# 4. SHAP 分析及相关图形输出（使用包装后的预测函数）
# -------------------------------

# 定义预测函数包装器，输入为 numpy 数组，转换为 DataFrame 后调用最佳模型
def predict_proba_func(data):
    # data 为 numpy 数组，转换为与训练时相同的 DataFrame 格式
    data_df = pd.DataFrame(data, columns=X_train.columns)
    return best_svm.predict_proba(data_df)

# 这里用 X_train 的数值形式作为背景数据
explainer = shap.KernelExplainer(predict_proba_func, X_train.values)
shap_values = explainer.shap_values(X_train.values)
sv_array = np.array(shap_values)  # 期望形状: (n_samples, n_features, n_classes)
print("sv_array.shape =", sv_array.shape)

plt.figure()
# 修改旧柱状图配色为 rainbow
matplotlib.rcParams["image.cmap"] = "rainbow"
shap.summary_plot(sv_array, X_train, plot_type="bar", show=False)
plt.tight_layout()
plt.savefig("shap_feature_bar.png")
plt.close()
print("SHAP 柱状图已保存：shap_feature_bar.png")

shap_summary_list = []
for i in range(len(classes)):
    sv_class = sv_array[:, :, i]
    for j, feature in enumerate(X_train.columns):
        mean_val = np.mean(np.abs(sv_class[:, j]))
        std_val = np.std(np.abs(sv_class[:, j]))
        shap_summary_list.append({
            "Class": f"Class {classes[i]}",
            "Feature": feature,
            "Mean_Abs_SHAP": mean_val,
            "Std_Abs_SHAP": std_val
        })
shap_details_df = pd.DataFrame(shap_summary_list)
shap_details_df.to_csv("shap_feature_details.csv", index=False)
print("SHAP 详情参数已保存至 shap_feature_details.csv")

# -------------------------------
# 新增部分：输出每张新图对应的聚合参数数据及图形
# -------------------------------

# (A) 新散点图：对 sv_array 按类别求绝对值和，得到 sv_sum (n_samples, n_features)
sv_sum = np.sum(np.abs(sv_array), axis=2)
new_scatter_rows = []
num_samples = X_train.shape[0]
num_features = X_train.shape[1]
features = X_train.columns.tolist()
for i_feat in range(num_features):
    for i_samp in range(num_samples):
        new_scatter_rows.append({
            "feature": features[i_feat],
            "sample": i_samp,
            "aggregated_shap": sv_sum[i_samp, i_feat]
        })
new_scatter_df = pd.DataFrame(new_scatter_rows)
new_scatter_df.to_csv("new_shap_scatter_data.csv", index=False)
print("新散点图参数数据已输出至 new_shap_scatter_data.csv")

plt.figure(figsize=(10, 5))
for i_feat in range(num_features):
    x_coords = np.random.normal(loc=i_feat, scale=0.05, size=num_samples)
    y_coords = sv_sum[:, i_feat]
    plt.scatter(x_coords, y_coords, s=10, alpha=0.6)
plt.xticks(range(num_features), features, rotation=90, fontsize=8)
plt.xlabel("Feature")
plt.ylabel("Aggregated SHAP Value")
plt.title("New Scatter Plot: Aggregated SHAP per Feature")
plt.tight_layout()
plt.savefig("new_shap_scatter_plot.png", dpi=150)
plt.close()
print("新散点图已保存至 new_shap_scatter_plot.png")

# (B) 新堆叠柱状图（基于特征）：计算每个类别下各特征的平均绝对 SHAP 值
new_bar_matrix = np.zeros((len(classes), num_features))
for i_cls in range(len(classes)):
    new_bar_matrix[i_cls, :] = np.mean(np.abs(sv_array[:, :, i_cls]), axis=0)
new_bar_rows = []
for i_cls in range(len(classes)):
    for j_feat in range(num_features):
        new_bar_rows.append({
            "class": classes[i_cls],
            "feature": features[j_feat],
            "mean_abs_shap": new_bar_matrix[i_cls, j_feat]
        })
new_bar_df = pd.DataFrame(new_bar_rows)
new_bar_df.to_csv("new_shap_stacked_bar_data.csv", index=False)
print("新堆叠柱状图参数数据已输出至 new_shap_stacked_bar_data.csv")

# 修改新堆叠柱状图（基于特征）：宽度保持不变，高度设为8，使用 "rainbow" 色带生成连续渐变的颜色序列
x_positions = np.arange(len(classes))
bottom_vals = np.zeros(len(classes))
plt.figure(figsize=(10, 8))
cmap_feat = plt.get_cmap("rainbow")
colors_feat = [cmap_feat(i / max(1, (num_features - 1))) for i in range(num_features)]
for j_feat in range(num_features):
    plt.bar(x_positions, new_bar_matrix[:, j_feat],
            bottom=bottom_vals,
            color=colors_feat[j_feat],
            label=features[j_feat])
    bottom_vals += new_bar_matrix[:, j_feat]
plt.xticks(x_positions, [f"Class {c}" for c in classes], rotation=45)
plt.xlabel("Class")
plt.ylabel("Accumulated Mean Absolute SHAP")
plt.title("New Stacked Bar Chart: Feature SHAP per Class")
plt.legend(bbox_to_anchor=(1.01, 1), loc='upper left', fontsize=6)
plt.tight_layout()
plt.savefig("new_shap_stacked_bar.png", dpi=150)
plt.close()
print("新堆叠柱状图已保存至 new_shap_stacked_bar.png")

# (C) 新堆叠柱状图（按影像）：横轴为类别，纵轴为各影像贡献
image_names = sorted(list({feat.split('_')[0] for feat in X_train.columns}))
image_bar_matrix = np.zeros((len(classes), len(image_names)))
for j, feat in enumerate(X_train.columns):
    img_name = feat.split('_')[0]
    img_index = image_names.index(img_name)
    for i_cls in range(len(classes)):
        image_bar_matrix[i_cls, img_index] += new_bar_matrix[i_cls, j]
image_bar_df = pd.DataFrame(image_bar_matrix, index=[f"Class {c}" for c in classes], columns=image_names)
image_bar_df.to_csv("new_shap_stacked_bar_image_data.csv")
print("新按影像堆叠柱状图参数数据已输出至 new_shap_stacked_bar_image_data.csv")

plt.figure(figsize=(10, 8))
bottom_vals = np.zeros(len(classes))
x_positions = np.arange(len(classes))
cmap_img = plt.get_cmap("rainbow")
colors_img = [cmap_img(i / max(1, (len(image_names) - 1))) for i in range(len(image_names))]
for j, img in enumerate(image_names):
    plt.bar(x_positions, image_bar_matrix[:, j],
            bottom=bottom_vals,
            color=colors_img[j],
            label=img)
    bottom_vals += image_bar_matrix[:, j]
plt.xticks(x_positions, [f"Class {c}" for c in classes], rotation=45)
plt.xlabel("Class")
plt.ylabel("Accumulated SHAP from Images")
plt.title("New Stacked Bar Chart: Image Contribution per Class")
plt.legend(bbox_to_anchor=(1.01, 1), loc='upper left', fontsize=8)
plt.tight_layout()
plt.savefig("new_shap_stacked_bar_image.png", dpi=150)
plt.close()
print("新按影像堆叠柱状图已保存至 new_shap_stacked_bar_image.png")

# (D) 新增强对比度热图：利用 new_bar_matrix 绘制热图，保持原配色 "viridis"，但通过 PowerNorm 改变拉伸方式
from matplotlib.colors import PowerNorm
vmin = 0
vmax = new_bar_matrix.max()
norm = PowerNorm(gamma=0.5, vmin=vmin, vmax=vmax)
new_heatmap_df = pd.DataFrame(new_bar_matrix, index=[f"Class {c}" for c in classes], columns=features)
new_heatmap_df.to_csv("new_shap_heatmap_data.csv")
print("新热图参数数据已输出至 new_shap_heatmap_data.csv")

plt.figure(figsize=(14, 5))
im = plt.imshow(new_bar_matrix, cmap="viridis", aspect="auto", norm=norm)
plt.colorbar(im, fraction=0.04, pad=0.02)
plt.xticks(range(num_features), features, rotation=90, fontsize=8)
plt.yticks(range(len(classes)), [f"Class {c}" for c in classes])
plt.title("New Heatmap: Mean Absolute SHAP per Class & Feature (Enhanced Contrast)")
plt.tight_layout()
plt.savefig("new_shap_heatmap.png", dpi=150)
plt.close()
print("新热图已保存至 new_shap_heatmap.png")
