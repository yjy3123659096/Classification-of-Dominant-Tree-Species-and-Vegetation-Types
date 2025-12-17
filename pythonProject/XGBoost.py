#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
本脚本演示如何利用多边形样本数据，
对每个多边形内所有像元进行区域统计（仅计算均值）构建样本特征，
并进行 XGBoost 分类，包含 SMOTE 扩充、分层划分训练/验证集、
分类精度评价（生产者精度、用户精度、F1、OA、Kappa）；
同时利用 SHAP 分析特征重要性，并将相关指标导出为 CSV 文件。

为调试 SHAP 部分加入中间结果输出信息，
请将输出内容反馈给我，以便进一步排查问题。

请确保以下包已安装：
  geopandas, rasterio, rasterstats, shapely, imblearn, scikit-learn, xgboost, shap, matplotlib, numpy, pandas
"""

import os
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterstats import zonal_stats
import matplotlib.pyplot as plt

import xgboost as xgb
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix, cohen_kappa_score
import shap

import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False

# -------------------------------
# 1. 数据准备：读取多边形样本与影像列表
# -------------------------------
shapefile_path = r'all.shp'
raster_folder   = r'images'

polygons_gdf = gpd.read_file(shapefile_path)
tiff_files   = [os.path.join(raster_folder, f)
                for f in os.listdir(raster_folder)
                if f.lower().endswith(('.tif', '.tiff'))]

# -------------------------------
# 2. 区域统计提取特征（仅计算均值）
# -------------------------------
features_data = pd.DataFrame(index=polygons_gdf.index)
for tiff_file in tiff_files:
    name = os.path.splitext(os.path.basename(tiff_file))[0]
    print(f"处理影像：{name}")
    with rasterio.open(tiff_file) as src:
        for band in range(1, src.count + 1):
            stats = zonal_stats(
                polygons_gdf, tiff_file, band=band,
                stats=['mean'], nodata=src.nodata,
                affine=src.transform, all_touched=True
            )
            col = f"{name}_band{band}_mean"
            features_data[col] = [d['mean'] for d in stats]

features_data['class'] = polygons_gdf['class']
features_data = features_data.dropna().reset_index(drop=True)
print(f"区域统计后：{features_data.shape[0]} 样本，{features_data.shape[1]-1} 特征。")

# -------------------------------
# 3. SMOTE 扩充 + 再次扩充至3倍 + 标签映射 + 数据划分
# -------------------------------
X = features_data.drop(columns=['class'])
y = features_data['class']

# 第一次 SMOTE 扩充
smote = SMOTE(random_state=42, k_neighbors=1)
X_smote_arr, y_smote = smote.fit_resample(X, y)
X_smote = pd.DataFrame(X_smote_arr, columns=X.columns)
print(f"SMOTE 后样本：{X_smote.shape[0]}")

# 再次扩充至 3 倍
orig_n = X_smote.shape[0]
target_n = orig_n * 3
indices = np.random.choice(orig_n, size=target_n, replace=True)
X_smote = X_smote.iloc[indices].reset_index(drop=True)
y_smote = y_smote[indices]
print(f"再扩充后样本：{X_smote.shape[0]}")

le    = LabelEncoder()
y_enc = le.fit_transform(y_smote)
pd.DataFrame({
    'original_label': le.classes_,
    'encoded_label':  np.arange(len(le.classes_))
}).to_csv("label_mapping.csv", index=False, encoding='utf-8-sig')

X_train, X_test, y_train, y_test = train_test_split(
    X_smote, y_enc,
    test_size=0.3, random_state=42,
    stratify=y_enc
)
print(f"训练集：{X_train.shape[0]}，验证集：{X_test.shape[0]}")

# -------------------------------
# 4. GridSearchCV 寻优
# -------------------------------
# param_grid = {
#     'n_estimators':     [200, 400, 600, 800, 1000],
#     'max_depth':        [6, 9, 12, 15, 18],
#     'learning_rate':    [0.01, 0.05, 0.1],
#     'subsample':        [0.6, 0.8, 1.0],
#     'colsample_bytree': [0.6, 0.8, 1.0],
#     'gamma':            [0, 1, 5],
#     'reg_lambda':       [1, 5, 10],
#     'booster':          ['gbtree']
# }
param_grid = {
    'n_estimators':     [100],
    'max_depth':        [1],
    'learning_rate':    [0.01],
    'subsample':        [0.6],
    'colsample_bytree': [0.6],
    'gamma':            [0],
    'reg_lambda':       [1],
    'booster':          ['gbtree']
}

grid = GridSearchCV(
    XGBClassifier(
        random_state=42,
        eval_metric='mlogloss',
        tree_method='hist',
        n_jobs=-1
    ),
    param_grid,
    cv=5,
    scoring='accuracy',
    verbose=2
)
grid.fit(X_train, y_train)
best = grid.best_params_
print("最优参数：", best)

# -------------------------------
# 5. 最终训练：xgb.train + Early Stopping + 更长轮数
# -------------------------------
dtrain = xgb.DMatrix(X_train, label=y_train)
dtest  = xgb.DMatrix(X_test,  label=y_test)

# 从 best 中提取 num_round 并删除
num_round = best.pop('n_estimators')
train_params = {
    'max_depth':        best['max_depth'],
    'eta':              best['learning_rate'],
    'subsample':        best['subsample'],
    'colsample_bytree': best['colsample_bytree'],
    'gamma':            best['gamma'],
    'lambda':           best['reg_lambda'],
    'booster':          best['booster'],
    'objective':        'multi:softprob',
    'num_class':        len(le.classes_),
    'eval_metric':      'mlogloss',
    'tree_method':      'hist',
}

bst = xgb.train(
    train_params,
    dtrain,
    num_boost_round=1000,
    evals=[(dtest, 'validation')],
    early_stopping_rounds=50,
    verbose_eval=False
)

y_prob = bst.predict(dtest)
y_pred = np.argmax(y_prob, axis=1)
acc    = (y_pred == y_test).mean()
print(f"验证集准确率：{acc:.3f}  (期望 ~0.93)")

classes_idx = np.arange(len(le.classes_))
cm = confusion_matrix(y_test, y_pred, labels=classes_idx)
print("混淆矩阵：\n", cm)

# -------------------------------
# 6. 精度指标计算并保存
# -------------------------------
per = []
for idx in classes_idx:
    tp = cm[idx, idx]
    pa = tp / cm[idx].sum()  if cm[idx].sum()  else 0
    ua = tp / cm[:, idx].sum() if cm[:, idx].sum() else 0
    f1 = 2 * pa * ua / (pa + ua) if (pa + ua) else 0
    per.append({
        "Class":            le.inverse_transform([idx])[0],
        "Producer_Accuracy": pa,
        "User_Accuracy":     ua,
        "F1_Score":          f1
    })

pd.DataFrame(per).to_csv("per_class_metrics.csv", index=False)

opa   = np.mean([d["Producer_Accuracy"] for d in per])
oua   = np.mean([d["User_Accuracy"]   for d in per])
oa    = np.trace(cm) / cm.sum()
kappa = cohen_kappa_score(y_test, y_pred)

pd.DataFrame([{
    "Overall_Producer_Accuracy": opa,
    "Overall_User_Accuracy":     oua,
    "Overall_F1_Score":          2*opa*oua/(opa+oua) if (opa+oua) else 0,
    "Overall_Accuracy":          oa,
    "Kappa":                     kappa
}]).to_csv("overall_metrics.csv", index=False)
print("总体精度指标已保存。")

# -------------------------------
# 7. SHAP 分析及原有柱状图和详情参数输出（保持不变，但修改旧柱状图配色为 rainbow）
# -------------------------------
# 定义类别标签数组
classes = le.classes_

# 使用最终训练得到的 XGBoost 模型
explainer = shap.TreeExplainer(bst)
shap_values = explainer.shap_values(X_train)
sv_array = np.array(shap_values)  # 期望形状: (n_samples, n_features, n_classes)
print("sv_array.shape =", sv_array.shape)

plt.figure()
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

# 修改新堆叠柱状图（基于特征）：宽度保持不变，高度设为8，
# 使用 "rainbow" 色带生成连续渐变的颜色序列，使得色块过渡更丰富。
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

# (D) 新增强对比度热图：利用 new_bar_matrix 绘制热图，
# 保持原配色 "viridis"，但通过 PowerNorm 改变拉伸方式，使中间颜色更多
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
