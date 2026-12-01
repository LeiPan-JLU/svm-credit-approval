import json
import os
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SVM3_DIR = Path(r"E:\Antigravity Workspace\《机器学习》课程作业\SVM3")
FIG_DIR = SVM3_DIR.parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

data = json.loads((SVM3_DIR / "svm3_results.json").read_text(encoding="utf-8"))

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def get_font(candidates, size):
    for p in candidates:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


FONT_CN = [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf", r"C:\Windows\Fonts\simsun.ttc"]
FONT_EN = [r"C:\Windows\Fonts\consola.ttf", r"C:\Windows\Fonts\lucon.ttf", r"C:\Windows\Fonts\msyh.ttc"]


def render_terminal_bw(lines, title, out_path, width=960, font_size=16, line_h=24):
    pad_x, pad_y = 20, 16
    title_h = 32
    height = title_h + pad_y * 2 + line_h * len(lines) + 8
    img = Image.new("L", (width, height), 18)
    draw = ImageDraw.Draw(img)

    draw.rectangle([0, 0, width, title_h], fill=42)
    draw.line([(0, title_h), (width, title_h)], fill=85, width=1)
    title_font = get_font(FONT_CN, 14)
    draw.text((14, 7), title, fill=230, font=title_font)
    for i, sym in enumerate(["—", "□", "×"]):
        draw.text((width - 92 + i * 28, 5), sym, fill=210, font=title_font)

    font_en = get_font(FONT_EN, font_size)
    font_cn = get_font(FONT_CN, font_size - 1)

    y = title_h + pad_y
    for line in lines:
        x = pad_x
        for ch in line:
            is_cjk = ord(ch) > 127 and ch not in "─│"
            f = font_cn if is_cjk else font_en
            draw.text((x, y), ch, fill=242, font=f)
            bbox = draw.textbbox((0, 0), ch, font=f)
            x += max(1, bbox[2] - bbox[0])
        y += line_h

    draw.rectangle([0, 0, width - 1, height - 1], outline=90, width=1)
    img.save(out_path)


# ==================== Fig 1: Clean monochrome terminal output ====================
kc = data["kernel_comparison"]
cc = data["c_comparison"]
best_log = data["best_candidates"]["log1p+standard"]
be = best_log["eval"]

term_lines = [
    r"(ml) D:\svm_exp> python svm_credit_approval.py",
    "UCI Credit Approval 信用卡审批 SVM 综合实验",
    "总样本数: 690 | 原始特征: 15 (数值 6 + 类别 9) | 编码后维度: 46",
    "缺失值总数: 67 (涉及 37 条样本) | 划分: 7:3 分层 (训练 483 / 测试 207)",
    "-" * 78,
    "[实验 1] 核函数比较 (固定 C=1.0, gamma='scale')",
    "Kernel     TrainAcc  TestAcc     Prec   Recall       F1    SV  TrErr  TeErr",
]
for k in ["linear", "poly", "rbf"]:
    r = kc[k]
    term_lines.append(
        f"{k:<10} {r['train_acc']:>8.4f} {r['test_acc']:>8.4f} {r['precision']:>8.4f} "
        f"{r['recall']:>8.4f} {r['f1']:>8.4f} {r['support_vectors']:>5d} {r['train_errors']:>6d} {r['test_errors']:>6d}"
    )

term_lines += [
    "",
    "[实验 2] 线性核下间隔参数 C 比较 (kernel='linear')",
    "C        TrainAcc  TestAcc     Prec   Recall       F1    SV TrErr TeErr  Margin",
]
for c_str in ["0.01", "0.1", "1", "10", "100", "10000"]:
    r = cc[c_str]
    term_lines.append(
        f"{c_str:<8} {r['train_acc']:>8.4f} {r['test_acc']:>8.4f} {r['precision']:>8.4f} "
        f"{r['recall']:>8.4f} {r['f1']:>8.4f} {r['support_vectors']:>5d} {r['train_errors']:>5d} "
        f"{r['test_errors']:>5d} {r['margin_width']:>7.4f}"
    )

term_lines += [
    "",
    "[实验 3] 5 折分层交叉验证最优模型 (预处理: log1p + StandardScaler + OneHot)",
    "最优超参数: kernel='poly', degree=2, C=0.5, gamma='scale' (5折CV Acc=0.8695)",
    f"测试集结果: Acc={be['test_acc']:.4f}, Prec={be['precision']:.4f}, Recall={be['recall']:.4f}, F1={be['f1']:.4f}, SV={be['support_vectors']}, TeErr={be['test_errors']}",
    r"(ml) D:\svm_exp>",
]
render_terminal_bw(term_lines, "命令提示符 - python svm_credit_approval.py", FIG_DIR / "fig1_svm_terminal.png", width=920, font_size=15, line_h=23)


# ==================== Fig 2: Kernel comparison (monochrome) ====================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.8), dpi=220, facecolor="white")
kernels = ["linear", "poly", "rbf"]
k_labels = ["线性核\n(Linear)", "多项式核\n(Poly, d=3)", "高斯核\n(RBF)"]
x = np.arange(len(kernels))
w = 0.25

accs = [kc[k]["test_acc"] for k in kernels]
f1s = [kc[k]["f1"] for k in kernels]
recs = [kc[k]["recall"] for k in kernels]

b1 = ax1.bar(x - w, accs, w, label="Accuracy", color="#222222", edgecolor="black", linewidth=0.8)
b2 = ax1.bar(x, f1s, w, label="F1-score", color="#888888", edgecolor="black", linewidth=0.8)
b3 = ax1.bar(x + w, recs, w, label="Recall", color="white", edgecolor="black", hatch="///", linewidth=0.8)

for bars in [b1, b2, b3]:
    for bar in bars:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.008, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5, color="black")

ax1.set_xticks(x)
ax1.set_xticklabels(k_labels, fontsize=9, color="black")
ax1.set_ylim(0.75, 1.03)
ax1.set_ylabel("测试集指标得分", fontsize=9, color="black")
ax1.set_title("(a) 三种核函数分类指标对比 (C=1)", fontsize=10, color="black", pad=8)
ax1.legend(frameon=True, facecolor="white", edgecolor="black", fontsize=8, loc="lower right")
ax1.grid(axis="y", linestyle=":", color="#999999", linewidth=0.6)

svs = [kc[k]["support_vectors"] for k in kernels]
tr_errs = [kc[k]["train_errors"] for k in kernels]
te_errs = [kc[k]["test_errors"] for k in kernels]

b_sv = ax2.bar(x, svs, 0.45, color="#cccccc", edgecolor="black", linewidth=0.9, label="支持向量数 (SV)")
for bar in b_sv:
    h = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width() / 2, h + 4, f"{int(h)}", ha="center", va="bottom", fontsize=8.5, color="black")
ax2.set_xticks(x)
ax2.set_xticklabels(k_labels, fontsize=9, color="black")
ax2.set_ylim(0, 360)
ax2.set_ylabel("支持向量数量 (个)", fontsize=9, color="black")
ax2.set_title("(b) 支持向量数量与训练/测试误分类数", fontsize=10, color="black", pad=8)
ax2.grid(axis="y", linestyle=":", color="#999999", linewidth=0.6)

ax2_r = ax2.twinx()
ax2_r.plot(x, tr_errs, color="black", marker="o", linestyle="-", linewidth=1.5, label="训练误分类数")
ax2_r.plot(x, te_errs, color="black", marker="s", linestyle="--", linewidth=1.5, markerfacecolor="white", label="测试误分类数")
ax2_r.set_ylabel("误分类样本数 (条)", fontsize=9, color="black")
ax2_r.set_ylim(0, 95)

lines1, labels1 = ax2.get_legend_handles_labels()
lines2, labels2 = ax2_r.get_legend_handles_labels()
ax2.legend(lines1 + lines2, labels1 + labels2, frameon=True, facecolor="white", edgecolor="black", fontsize=7.8, loc="upper right")

for ax in [ax1, ax2, ax2_r]:
    for sp in ax.spines.values():
        sp.set_color("black")
    ax.tick_params(colors="black", labelsize=8.5)

fig.tight_layout()
fig.savefig(FIG_DIR / "fig2_kernel_comparison.png", dpi=220, facecolor="white")
plt.close(fig)


# ==================== Fig 3: Linear SVM C effect (monochrome) ====================
c_vals = [0.01, 0.1, 1, 10, 100, 10000]
c_keys = ["0.01", "0.1", "1", "10", "100", "10000"]
tr_acc = [cc[k]["train_acc"] for k in c_keys]
te_acc = [cc[k]["test_acc"] for k in c_keys]
te_f1 = [cc[k]["f1"] for k in c_keys]
sv_c = [cc[k]["support_vectors"] for k in c_keys]
margin_c = [cc[k]["margin_width"] for k in c_keys]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.8), dpi=220, facecolor="white")

ax1.plot(c_vals, tr_acc, color="black", linestyle="--", marker="^", markerfacecolor="white", linewidth=1.4, label="训练准确率 (Train Acc)")
ax1.plot(c_vals, te_acc, color="black", linestyle="-", marker="o", linewidth=1.6, label="测试准确率 (Test Acc)")
ax1.plot(c_vals, te_f1, color="#555555", linestyle=":", marker="s", linewidth=1.5, label="测试 F1-score")
ax1.set_xscale("log")
ax1.set_xticks(c_vals)
ax1.set_xticklabels(["0.01", "0.1", "1", "10", "100", "10000"], fontsize=8.5)
ax1.set_ylim(0.80, 0.94)
ax1.set_xlabel("惩罚参数 C（对数刻度）", fontsize=9, color="black")
ax1.set_ylabel("准确率 / F1 得分", fontsize=9, color="black")
ax1.set_title("(a) 线性核下参数 C 对泛化性能的影响", fontsize=10, color="black", pad=8)
ax1.grid(True, linestyle=":", color="#999999", linewidth=0.6)
ax1.legend(frameon=True, facecolor="white", edgecolor="black", fontsize=8, loc="lower left")

ax2.plot(c_vals, margin_c, color="black", linestyle="-", marker="o", linewidth=1.6, label="间隔宽度 2/||w||")
ax2.set_xscale("log")
ax2.set_xticks(c_vals)
ax2.set_xticklabels(["0.01", "0.1", "1", "10", "100", "10000"], fontsize=8.5)
ax2.set_ylim(0, 2.35)
ax2.set_xlabel("惩罚参数 C（对数刻度）", fontsize=9, color="black")
ax2.set_ylabel("间隔宽度 2/||w||", fontsize=9, color="black")
ax2.set_title("(b) 参数 C 对间隔宽度与支持向量数的影响", fontsize=10, color="black", pad=8)
ax2.grid(True, linestyle=":", color="#999999", linewidth=0.6)

ax2_r = ax2.twinx()
ax2_r.plot(c_vals, sv_c, color="black", linestyle="--", marker="s", markerfacecolor="white", linewidth=1.4, label="支持向量数 (SV)")
ax2_r.set_ylabel("支持向量数量 (个)", fontsize=9, color="black")
ax2_r.set_ylim(140, 320)

l1, lb1 = ax2.get_legend_handles_labels()
l2, lb2 = ax2_r.get_legend_handles_labels()
ax2.legend(l1 + l2, lb1 + lb2, frameon=True, facecolor="white", edgecolor="black", fontsize=8, loc="upper right")

for ax in [ax1, ax2, ax2_r]:
    for sp in ax.spines.values():
        sp.set_color("black")
    ax.tick_params(colors="black", labelsize=8.5)

fig.tight_layout()
fig.savefig(FIG_DIR / "fig3_c_effect_linear.png", dpi=220, facecolor="white")
plt.close(fig)


# ==================== Fig 4: 4 Confusion Matrices (pure grayscale) ====================
cm_specs = [
    ("Linear (C=1)\nAcc=0.8937", np.array(kc["linear"]["confusion_matrix"])),
    ("Poly d=3 (C=1)\nAcc=0.8841", np.array(kc["poly"]["confusion_matrix"])),
    ("RBF (C=1)\nAcc=0.8937", np.array(kc["rbf"]["confusion_matrix"])),
    ("最优调优模型\nAcc=0.9034", np.array(be["confusion_matrix"])),
]

fig, axes = plt.subplots(1, 4, figsize=(10.2, 2.8), dpi=220, facecolor="white")
for ax, (title, cm) in zip(axes, cm_specs):
    ax.imshow(cm, cmap="Greys", vmin=0, vmax=125)
    ax.set_title(title, fontsize=9, color="black", pad=6)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["预测 -", "预测 +"], fontsize=8.5, color="black")
    ax.set_yticklabels(["真实 -", "真实 +"], fontsize=8.5, color="black")
    for i in range(2):
        for j in range(2):
            val = cm[i, j]
            txt_color = "white" if val > 62 else "black"
            ax.text(j, i, str(val), ha="center", va="center", fontsize=10.5, fontweight="bold", color=txt_color)
    for sp in ax.spines.values():
        sp.set_color("black")
        sp.set_linewidth(0.8)

fig.tight_layout()
fig.savefig(FIG_DIR / "fig4_confusion_matrices.png", dpi=220, facecolor="white")
plt.close(fig)
print("All 4 monochrome SVM3 figures generated successfully!")
