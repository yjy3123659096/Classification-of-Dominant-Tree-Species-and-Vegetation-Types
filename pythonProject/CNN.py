#!/usr/bin/env python
# -*- coding: utf-8 -*-
import os
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterstats import zonal_stats
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv1D, Flatten, Dropout, MaxPooling1D
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split, KFold
from imblearn.over_sampling import SMOTE
from sklearn.metrics import accuracy_score, confusion_matrix, cohen_kappa_score
from sklearn.preprocessing import StandardScaler
import shap

import matplotlib

matplotlib.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体
matplotlib.rcParams['axes.unicode_minus'] = False  # 正常显示负号

# 为避免路径中含有非ASCII字符导致内部错误，指定纯ASCII的临时文件夹
os.environ["JOBLIB_TEMP_FOLDER"] = r"C:\tmp"
if not os.path.exists(r"C:\tmp"):
    os.makedirs(r"C:\tmp")

# ===============================
# 1. 数据准备：读取多边形样本与影像列表
# ===============================
shapefile_path = r'all.shp'
raster_folder = r'images'

polygons_gdf = gpd.read_file(shapefile_path)
# 如需要转换坐标系，请解除下面注释并修改EPSG代码
# polygons_gdf = polygons_gdf.to_crs("EPSG:XXXX")

tiff_files = [os.path.join(raster_folder, f) for f in os.listdir(raster_folder)
              if f.lower().endswith(('.tif', '.tiff'))]

# ===============================
# 2. 利用区域统计提取特征（仅计算均值）
# ===============================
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
print(f"区域统计后，共计 {features_data.shape[0]} 个样本，每个样本有 {features_data.shape[1] - 1} 个特征（不含类别）。")

# ===============================
# 3. 标签映射及特征归一化
# ===============================
original_labels = np.unique(features_data['class'])
label_mapping = {label: idx for idx, label in enumerate(original_labels)}
features_data['class_mapped'] = features_data['class'].map(label_mapping)
print("标签映射关系：")
for old_label, new_label in label_mapping.items():
    print(f"原标签 {old_label} 映射到 新标签 {new_label}")

y = features_data['class_mapped']
X = features_data.drop(columns=['class', 'class_mapped'])

# 标准化特征
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X = pd.DataFrame(X_scaled, columns=X.columns)

# ===============================
# 4. SMOTE扩充及独立测试集拆分
# ===============================
# 目标：扩充后样本数量为目前SMOTE默认扩充后样本数量的3倍
# 先获取原始标签分布
counts = np.bincount(y)
target = counts.max()  # 默认SMOTE扩充每个类别达到该数量
new_strategy = {cls: 3 * target for cls in np.unique(y)}
smote = SMOTE(random_state=42, k_neighbors=1, sampling_strategy=new_strategy)
X_smote_array, y_smote = smote.fit_resample(X, y)
X_smote = pd.DataFrame(X_smote_array, columns=X.columns)
print(f"SMOTE扩充后样本总数：{X_smote.shape[0]}")  # 期望约为612

# 对每个类别留出30%作为最终独立测试集，其余70%作为CV集（ stratified 方式保证各类别比例）
X_cv, X_final, y_cv, y_final = train_test_split(X_smote, y_smote, test_size=0.3,
                                                random_state=42, stratify=y_smote)
print(f"交叉验证集样本数：{X_cv.shape[0]}；最终独立测试集样本数：{X_final.shape[0]}")


# ===============================
# 5. CNN模型构建函数
# ===============================
def build_model(input_shape, num_classes):
    model = Sequential()
    model.add(Conv1D(128, kernel_size=3, activation='relu', input_shape=input_shape))
    model.add(MaxPooling1D(pool_size=2))
    model.add(Dropout(0.4))
    model.add(Conv1D(128, kernel_size=3, activation='relu'))
    model.add(MaxPooling1D(pool_size=2))
    model.add(Dropout(0.4))
    model.add(Flatten())
    model.add(Dense(256, activation='relu'))
    model.add(Dropout(0.4))
    model.add(Dense(num_classes, activation='softmax'))
    model.compile(optimizer=Adam(learning_rate=0.001),
                  loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model


num_classes = len(np.unique(y))
input_shape = (X_cv.shape[1], 1)

# ===============================
# 6. KFold交叉验证（CV集上），n_splits=3
# ===============================
kf = KFold(n_splits=3, shuffle=True, random_state=42)
cv_fold_accuracies = []

# 收集每折预测结果（用于后续合并评估整个CV集）
all_val_idx = []
all_val_preds = []
all_val_true = []

for fold, (train_index, val_index) in enumerate(kf.split(X_cv), 1):
    X_train_fold = X_cv.iloc[train_index]
    X_val_fold = X_cv.iloc[val_index]
    y_train_fold = y_cv.iloc[train_index]
    y_val_fold = y_cv.iloc[val_index]

    # 重塑数据为 (样本数, 特征数, 1)
    X_train_fold_reshaped = X_train_fold.values.reshape((X_train_fold.shape[0], X_train_fold.shape[1], 1))
    X_val_fold_reshaped = X_val_fold.values.reshape((X_val_fold.shape[0], X_val_fold.shape[1], 1))

    print(f"【折 {fold}】开始训练...")
    model_cv = build_model(input_shape=input_shape, num_classes=num_classes)
    history = model_cv.fit(X_train_fold_reshaped, y_train_fold, epochs=40, batch_size=32,
                           validation_data=(X_val_fold_reshaped, y_val_fold), verbose=1)
    fold_acc = history.history['val_accuracy'][-1]
    print(f"【折 {fold}】验证集最后准确率：{fold_acc:.4f}")
    cv_fold_accuracies.append(fold_acc)

    # 保存当前折验证集的索引、预测与真实标签
    preds = np.argmax(model_cv.predict(X_val_fold_reshaped, batch_size=32), axis=1)
    all_val_idx.extend(val_index)
    all_val_preds.extend(preds)
    all_val_true.extend(y_val_fold)

print(f"KFold CV平均验证准确率：{np.mean(cv_fold_accuracies):.4f}")

# 这里计算整个CV集上的指标（基于交叉验证所有折的合并结果）
cv_fold_true = np.array(all_val_true)
cv_fold_preds = np.array(all_val_preds)
cm_cv = confusion_matrix(cv_fold_true, cv_fold_preds, labels=sorted(np.unique(y)))
print("CV集整体混淆矩阵:")
print(cm_cv)

# ===============================
# 7. 最终模型训练及独立测试集评估
# ===============================
# 在整个CV集上训练最终模型
X_cv_reshaped = X_cv.values.reshape((X_cv.shape[0], X_cv.shape[1], 1))
final_model = build_model(input_shape=input_shape, num_classes=num_classes)
final_model.fit(X_cv_reshaped, y_cv, epochs=40, batch_size=32, verbose=1)

# 在独立测试集上进行评估
X_final_reshaped = X_final.values.reshape((X_final.shape[0], X_final.shape[1], 1))
final_predictions = np.argmax(final_model.predict(X_final_reshaped, batch_size=32), axis=1)
final_accuracy = accuracy_score(y_final, final_predictions)
print(f"最终独立测试集准确率：{final_accuracy:.4f}")

cm_final = confusion_matrix(y_final, final_predictions, labels=sorted(np.unique(y)))
print("独立测试集混淆矩阵:")
print(cm_final)

# ===============================
# 8. 基于整个CV集计算精度输出
# ===============================
# 使用整个CV集的预测结果（cv_fold_preds 与 cv_fold_true）计算各类指标
labels_sorted = sorted(np.unique(y))
per_class_metrics = []
for i, cls in enumerate(labels_sorted):
    row_sum = np.sum(cm_cv[i, :])
    col_sum = np.sum(cm_cv[:, i])
    producer_acc = cm_cv[i, i] / row_sum if row_sum > 0 else 0
    user_acc = cm_cv[i, i] / col_sum if col_sum > 0 else 0
    f1 = 2 * producer_acc * user_acc / (producer_acc + user_acc) if (producer_acc + user_acc) > 0 else 0
    per_class_metrics.append({
        "Class": cls,
        "Producer_Accuracy": producer_acc,
        "User_Accuracy": user_acc,
        "F1_Score": f1
    })
per_class_df = pd.DataFrame(per_class_metrics)
per_class_df.to_csv("per_class_metrics.csv", index=False)
print("每类别精度指标已保存至 per_class_metrics.csv")

overall_producer = np.mean([m["Producer_Accuracy"] for m in per_class_metrics])
overall_user = np.mean([m["User_Accuracy"] for m in per_class_metrics])
overall_f1 = 2 * overall_producer * overall_user / (overall_producer + overall_user) if (
                                                                                                    overall_producer + overall_user) > 0 else 0
overall_accuracy_cv = np.trace(cm_cv) / np.sum(cm_cv)
kappa_cv = cohen_kappa_score(cv_fold_true, cv_fold_preds)
overall_metrics = {
    "Overall_Producer_Accuracy": overall_producer,
    "Overall_User_Accuracy": overall_user,
    "Overall_F1_Score": overall_f1,
    "Overall_Accuracy": overall_accuracy_cv,
    "Kappa": kappa_cv
}
overall_df = pd.DataFrame([overall_metrics])
overall_df.to_csv("overall_metrics.csv", index=False)
print("整体CV集精度指标已保存至 overall_metrics.csv")


# ===============================
# 9. SHAP 分析及相关图形输出（基于CV集）
# ===============================
def predict_proba_func(data):
    data_df = pd.DataFrame(data, columns=X_cv.columns)
    data_reshaped = data_df.values.reshape((data_df.shape[0], data_df.shape[1], 1))
    return final_model.predict(data_reshaped, batch_size=32)


classes = sorted(np.unique(y))
explainer = shap.KernelExplainer(predict_proba_func, X_cv.values)
shap_values = explainer.shap_values(X_cv.values)
sv_array = np.array(shap_values)  # 期望形状：(n_samples, n_features, n_classes)
print("sv_array.shape =", sv_array.shape)

# ---------- SHAP 柱状图 ----------
plt.figure()
matplotlib.rcParams["image.cmap"] = "rainbow"
shap.summary_plot(sv_array, X_cv, plot_type="bar", show=False)
plt.tight_layout()
plt.savefig("shap_feature_bar.png")
plt.close()
print("SHAP 柱状图已保存：shap_feature_bar.png")

# ---------- SHAP 详情数据 ----------
shap_summary_list = []
for i in range(len(classes)):
    sv_class = sv_array[:, :, i]
    for j, feature in enumerate(X_cv.columns):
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

# ---------- SHAP 散点图 ----------
sv_sum = np.sum(np.abs(sv_array), axis=2)  # (n_samples, n_features)
new_scatter_rows = []
num_samples = X_cv.shape[0]
num_features = X_cv.shape[1]
features = X_cv.columns.tolist()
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

# ---------- 新堆叠柱状图（按类别） ----------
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

plt.figure(figsize=(10, 8))
x_positions = np.arange(len(classes))
bottom_vals = np.zeros(len(classes))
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

# ---------- 新堆叠柱状图（按影像） ----------
image_names = sorted(list({feat.split('_')[0] for feat in X_cv.columns}))
image_bar_matrix = np.zeros((len(classes), len(image_names)))
for j, feat in enumerate(X_cv.columns):
    img_name = feat.split('_')[0]
    img_index = image_names.index(img_name)
    for i_cls in range(len(classes)):
        image_bar_matrix[i_cls, img_index] += new_bar_matrix[i_cls, j]
image_bar_df = pd.DataFrame(image_bar_matrix, index=[f"Class {c}" for c in classes], columns=image_names)
image_bar_df.to_csv("new_shap_stacked_bar_image_data.csv", index=False)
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

# ---------- 新增强对比度热图 ----------
from matplotlib.colors import PowerNorm

vmin = 0
vmax = new_bar_matrix.max()
norm = PowerNorm(gamma=0.5, vmin=vmin, vmax=vmax)
new_heatmap_df = pd.DataFrame(new_bar_matrix, index=[f"Class {c}" for c in classes], columns=features)
new_heatmap_df.to_csv("new_shap_heatmap_data.csv", index=False)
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
