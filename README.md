# Kaggle Titanic · Pure NumPy MLP

一个不依赖 scikit-learn、PyTorch 或 TensorFlow 的 Titanic 二分类项目。使用 NumPy 手写 Softmax、交叉熵、两层 ReLU MLP、He 初始化与反向传播，并通过验证集误差分析加入 `Name` 中的称谓特征。

**最佳 Kaggle Public Score：0.76555**  
**对应本地验证准确率：0.81006（179 条验证样本）**

## 实验结果

| 版本 | 模型与输入 | 本地验证准确率 | Kaggle Public Score |
|---|---|---:|---:|
| Baseline | 6 特征，Softmax 线性分类器 | 0.74302 | 0.75358 |
| MLP v1 | 6 特征，一层 ReLU MLP | 0.77095 | 0.75119 |
| MLP v2 | 6 特征，两层 ReLU + He 初始化 | 0.78212 | 0.74880 |
| MLP v3 | 7 特征，两层 ReLU + He + Title | **0.81006** | **0.76555** |

说明：模型复杂化并没有自动提高排行榜分数。最终有效改进来自“查看验证集错误 → 按舱级和性别定位高错误群体 → 从 `Name` 提取 Title → 验证特征区分度 → 重训并复查错误分布”。

## 最终模型

- 输入：`Pclass, Sex, Age, SibSp, Parch, Fare, Title_int`
- 结构：`7 → 16 → 16 → 2`
- 隐藏层：ReLU
- 输出层：Softmax
- 损失函数：交叉熵
- 优化：全批量梯度下降
- 初始化：He 初始化，随机种子 42
- 学习率：0.01
- 迭代次数：1000
- 数据划分：712 条训练、179 条验证，固定随机划分

## 项目结构

```text
kaggle-titanic/
├── notebooks/
│   └── 01_explore.ipynb       # 原始实验过程与输出
├── src/
│   └── train_titanic_mlp.py   # 最佳版本的独立复现脚本
├── docs/
│   └── solution_zh.md         # 完整中文题解
├── data/                      # 本地 Kaggle 数据，不上传
├── submissions/               # 本地提交与参数文件，不上传
├── requirements.txt
└── .gitignore
```

原始 notebook 保留了实验顺序和阶段性结果，部分早期单元使用后来被替换的特征与参数。**复现最佳版本请以 `src/train_titanic_mlp.py` 为准。**

## 复现方法

1. 从 Kaggle Titanic 页面下载 `train.csv` 和 `test.csv`，放入 `data/`。
2. 创建 Python 3.11 环境并安装依赖：

```bash
pip install -r requirements.txt
```

3. 在项目根目录运行：

```bash
python src/train_titanic_mlp.py
```

脚本会输出训练与验证准确率、验证集分组错误率，并在 `submissions/` 生成：

- `mlp2_relu_He_title-v3_reproduced.csv`
- `mlp2_relu_He_title-v3_reproduced_params.npz`

## 已知限制

- 验证集只有 179 人，且用同一验证集选择了迭代次数，验证峰值偏乐观。
- Kaggle 公共排行榜同样只是有限样本，小幅差异不宜过度解释。
- `Title_int` 使用 0～4 整数编码并标准化，引入了并不存在的顺序关系；后续可改为独热编码。
- 当前模型只使用 80% 数据训练，以保留独立验证集；没有用全部 891 条数据重训最终提交模型。
- 本项目是学习记录，不追求继续堆特征或刷新排行榜。

完整推导、错误实验和调试记录见 [中文题解](docs/solution_zh.md)。
