"""
第三次实验课：SVM 综合应用作业
数据集：UCI Credit Approval（信用卡申请审批，ID=27）
任务：
1. 数据读取、缺失值处理、特征编码与标准化（7:3 分层划分，严格防止数据泄露）
2. 固定 C=1，比较线性核、多项式核（degree=3）与 RBF 核的分类效果
3. 固定线性核，比较 C=0.01, 0.1, 1, 10, 100, 10000 时的分类指标、支持向量数、误分类数与间隔宽度
4. 通过训练集 5 折交叉验证与特征变换设计效果最优的 SVM 模型，并在独立测试集上验证
"""

import json
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
DATA_PATH = HERE.parent.parent / "data" / "crx.data"


def load_data(path: Path):
    cols = [f"A{i}" for i in range(1, 16)] + ["Class"]
    df = pd.read_csv(path, header=None, names=cols, na_values="?")
    X = df.drop(columns=["Class"])
    y = df["Class"].map({"+": 1, "-": 0}).to_numpy()
    num_cols = ["A2", "A3", "A8", "A11", "A14", "A15"]
    cat_cols = [c for c in X.columns if c not in num_cols]
    return df, X, y, num_cols, cat_cols


def build_preprocessor(num_cols, cat_cols, use_log=False):
    if use_log:
        # 对明显右偏的非负数值特征做 log1p 压缩，再标准化
        skew_cols = ["A3", "A8", "A11", "A14", "A15"]
        normal_num_cols = ["A2"]
        skew_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("log1p", FunctionTransformer(np.log1p, validate=False)),
            ("scaler", StandardScaler()),
        ])
        norm_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        return ColumnTransformer([
            ("skew_num", skew_pipe, skew_cols),
            ("norm_num", norm_pipe, normal_num_cols),
            ("cat", cat_pipe, cat_cols),
        ])
    else:
        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        return ColumnTransformer([
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ])


def evaluate_svm(pipe, X_train, y_train, X_test, y_test):
    pipe.fit(X_train, y_train)
    tr_pred = pipe.predict(X_train)
    te_pred = pipe.predict(X_test)
    svc = pipe.named_steps["svc"]

    tr_err = int(np.sum(tr_pred != y_train))
    te_err = int(np.sum(te_pred != y_test))
    cm = confusion_matrix(y_test, te_pred)

    # 统计训练集上的间隔违例样本数（y_i * f(x_i) < 1）
    X_tr_trans = pipe.named_steps["prep"].transform(X_train)
    dec_tr = svc.decision_function(X_tr_trans)
    y_signed = np.where(y_train == 1, 1, -1)
    margin_violations = int(np.sum(y_signed * dec_tr < 1.0 - 1e-6))

    # 线性核时可精确计算 ||w|| 与间隔宽度 2/||w||
    w_norm = None
    margin_width = None
    if svc.kernel == "linear":
        w_norm = float(np.linalg.norm(svc.coef_))
        margin_width = float(2.0 / w_norm) if w_norm > 0 else None

    return {
        "train_acc": float(accuracy_score(y_train, tr_pred)),
        "test_acc": float(accuracy_score(y_test, te_pred)),
        "precision": float(precision_score(y_test, te_pred, zero_division=0)),
        "recall": float(recall_score(y_test, te_pred, zero_division=0)),
        "f1": float(f1_score(y_test, te_pred, zero_division=0)),
        "support_vectors": int(np.sum(svc.n_support_)),
        "n_support_per_class": [int(v) for v in svc.n_support_],
        "train_errors": tr_err,
        "test_errors": te_err,
        "margin_violations": margin_violations,
        "w_norm": w_norm,
        "margin_width": margin_width,
        "confusion_matrix": cm.tolist(),
        "report_text": classification_report(y_test, te_pred, target_names=["未通过(-)", "通过(+)"], digits=4),
    }


def main():
    df, X, y, num_cols, cat_cols = load_data(DATA_PATH)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )

    prep_sample = build_preprocessor(num_cols, cat_cols, use_log=False)
    X_tr_dim = prep_sample.fit_transform(X_train).shape[1]

    print("=" * 68)
    print("UCI Credit Approval 信用卡审批 SVM 综合实验")
    print(f"总样本数: {len(df)} | 原始特征: 15 (数值 6 + 类别 9) | 编码后维度: {X_tr_dim}")
    print(f"缺失值总数: {int(df.isna().sum().sum())} (涉及 {int(df.isna().any(axis=1).sum())} 条样本)")
    print(f"划分方式: 7:3 分层划分 -> 训练集 {len(X_train)} 条, 测试集 {len(X_test)} 条")
    print("=" * 68)

    # -------------------- 实验 1：核函数比较 (C=1) --------------------
    print("\n[实验 1] 核函数比较 (固定 C=1.0, gamma='scale')")
    print(f"{'Kernel':<10} {'TrainAcc':>8} {'TestAcc':>8} {'Prec':>8} {'Recall':>8} {'F1':>8} {'SV':>5} {'TrErr':>6} {'TeErr':>6}")
    print("-" * 74)
    kernel_results = {}
    for k in ["linear", "poly", "rbf"]:
        svc = SVC(kernel=k, C=1.0, degree=3, gamma="scale", random_state=42)
        pipe = Pipeline([("prep", build_preprocessor(num_cols, cat_cols, use_log=False)), ("svc", svc)])
        res = evaluate_svm(pipe, X_train, y_train, X_test, y_test)
        kernel_results[k] = res
        print(
            f"{k:<10} {res['train_acc']:>8.4f} {res['test_acc']:>8.4f} "
            f"{res['precision']:>8.4f} {res['recall']:>8.4f} {res['f1']:>8.4f} "
            f"{res['support_vectors']:>5d} {res['train_errors']:>6d} {res['test_errors']:>6d}"
        )

    # -------------------- 实验 2：线性核下间隔参数 C 比较 --------------------
    print("\n[实验 2] 线性核下间隔参数 C 比较 (kernel='linear')")
    print(f"{'C':<8} {'TrainAcc':>8} {'TestAcc':>8} {'Prec':>8} {'Recall':>8} {'F1':>8} {'SV':>5} {'TrErr':>5} {'TeErr':>5} {'Margin':>8}")
    print("-" * 82)
    c_values = [0.01, 0.1, 1, 10, 100, 10000]
    c_results = {}
    for C in c_values:
        svc = SVC(kernel="linear", C=C, random_state=42)
        pipe = Pipeline([("prep", build_preprocessor(num_cols, cat_cols, use_log=False)), ("svc", svc)])
        res = evaluate_svm(pipe, X_train, y_train, X_test, y_test)
        c_results[str(C)] = res
        print(
            f"{C:<8g} {res['train_acc']:>8.4f} {res['test_acc']:>8.4f} "
            f"{res['precision']:>8.4f} {res['recall']:>8.4f} {res['f1']:>8.4f} "
            f"{res['support_vectors']:>5d} {res['train_errors']:>5d} {res['test_errors']:>5d} "
            f"{res['margin_width']:>8.4f}"
        )

    # -------------------- 实验 3：设计最优 SVM 模型（5 折分层交叉验证） --------------------
    print("\n[实验 3] 基于训练集 5 折分层交叉验证的最优 SVM 模型设计")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    param_grid = [
        {
            "svc__kernel": ["rbf"],
            "svc__C": [0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0],
            "svc__gamma": ["scale", 0.005, 0.01, 0.02, 0.03, 0.05, 0.1],
        },
        {
            "svc__kernel": ["linear"],
            "svc__C": [0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0],
        },
        {
            "svc__kernel": ["poly"],
            "svc__degree": [2, 3],
            "svc__C": [0.1, 0.5, 1.0, 5.0, 10.0],
            "svc__gamma": ["scale", 0.01, 0.05],
        },
    ]

    best_candidates = {}
    for prep_name, use_log in [("standard", False), ("log1p+standard", True)]:
        pipe = Pipeline([
            ("prep", build_preprocessor(num_cols, cat_cols, use_log=use_log)),
            ("svc", SVC(random_state=42)),
        ])
        gs = GridSearchCV(pipe, param_grid, cv=cv, scoring="f1", n_jobs=-1, refit=True)
        gs.fit(X_train, y_train)
        best_res = evaluate_svm(gs.best_estimator_, X_train, y_train, X_test, y_test)
        best_candidates[prep_name] = {
            "cv_best_f1": float(gs.best_score_),
            "best_params": gs.best_params_,
            "eval": best_res,
        }
        print(f"预处理={prep_name:<15} | 5折CV F1={gs.best_score_:.4f} | 最优参数={gs.best_params_}")
        print(
            f"  -> 测试集: Acc={best_res['test_acc']:.4f}, Prec={best_res['precision']:.4f}, "
            f"Recall={best_res['recall']:.4f}, F1={best_res['f1']:.4f}, SV={best_res['support_vectors']}, "
            f"TeErr={best_res['test_errors']}"
        )

    # 选出 5 折交叉验证 F1 最高的方案作为最终设计的最优模型
    winner_key = max(best_candidates.keys(), key=lambda k: best_candidates[k]["cv_best_f1"])
    winner = best_candidates[winner_key]
    print(f"\n最终选定最优模型（预处理={winner_key}）测试集分类报告：")
    print(winner["eval"]["report_text"])

    summary = {
        "dataset": {
            "total_samples": len(df),
            "train_samples": len(X_train),
            "test_samples": len(X_test),
            "encoded_dim": int(X_tr_dim),
            "missing_cells": int(df.isna().sum().sum()),
            "missing_rows": int(df.isna().any(axis=1).sum()),
            "pos_count": int(np.sum(y == 1)),
            "neg_count": int(np.sum(y == 0)),
        },
        "kernel_comparison": kernel_results,
        "c_comparison": c_results,
        "best_candidates": best_candidates,
        "winner_key": winner_key,
    }
    (HERE / "svm3_results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("结果已保存至 svm3_results.json")


if __name__ == "__main__":
    main()
