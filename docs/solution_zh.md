# Titanic 题解：从 Softmax Baseline 到纯 NumPy 两层 MLP

## 1. 任务与最终结果

Kaggle Titanic 是根据乘客信息预测其是否幸存的二分类任务。提交文件包含 `PassengerId` 和 `Survived`，评分指标为准确率。

本项目没有调用现成机器学习模型，而是用 NumPy 手写前向传播、Softmax、交叉熵、反向传播和参数更新。最终版本加入从 `Name` 提取的称谓特征，获得：

- 本地训练准确率：0.82865；
- 本地验证准确率：0.81006；
- Kaggle Public Score：0.76555。

项目最有价值的部分不是 0.76555 本身，而是完整经历了：数据预处理、建立基线、模型迭代、发现实现错误、验证集误差分析、特征工程和提交对照。

## 2. 数据检查与预处理

训练集有 891 条记录，测试集有 418 条。主要缺失情况：

| 列 | 训练集缺失数 | 测试集缺失数 |
|---|---:|---:|
| Age | 177 | 86 |
| Fare | 0 | 1 |
| Cabin | 687 | 327 |
| Embarked | 2 | 0 |

本项目没有使用缺失严重且处理成本较高的 `Cabin`，也没有使用 `Ticket` 和 `Embarked`。

基础预处理如下：

1. `Age` 用训练集年龄中位数补齐；
2. `Fare` 用训练集票价中位数补齐；
3. `Sex` 映射为 male=0、female=1；
4. 只用训练划分计算标准化均值和标准差；
5. 验证集和测试集复用同一套预处理参数。

关键是：**测试集不能反过来参与中位数、均值或标准差的计算。**这些也是预处理阶段从训练数据估计出的参数。

## 3. 固定训练集与验证集

使用随机种子 42 打乱 891 条训练数据，前 80% 作为训练集，剩余 20% 作为验证集：

```python
rng = np.random.default_rng(42)
indices = rng.permutation(X.shape[0])
split_index = int(X.shape[0] * 0.8)
train_indices = indices[:split_index]
val_indices = indices[split_index:]
```

得到 712 条训练样本和 179 条验证样本。固定划分使不同模型可以在同一批验证样本上比较。

## 4. Baseline：Softmax 线性分类器

输入为六个特征：

```text
Pclass, Sex, Age, SibSp, Parch, Fare
```

模型没有隐藏层：

```text
scores = X @ W + b
probs = softmax(scores)
```

Softmax 按行计算，并在指数运算前减去每行最大值，避免指数溢出：

```python
def softmax(x):
    x = x - np.max(x, axis=1, keepdims=True)
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)
```

使用交叉熵损失。Softmax 与交叉熵组合后，类别分数的梯度可以写为：

```python
dscores = probs.copy()
dscores[np.arange(batch_size), y_train] -= 1
dscores /= batch_size
```

其中正确类别的梯度为 `prob - 1`，其他类别为 `prob`。再用矩阵乘法得到 `dW` 和 `db`，进行全批量梯度下降。

Baseline 使用学习率 0.1、1000 次迭代，得到：

- 训练准确率约 80.76%；
- 验证准确率约 74.30%；
- Kaggle Public Score：0.75358。

Baseline 的作用是提供参照：后续改进如果不能稳定超过它，就不能仅凭“模型更复杂”宣称进步。

## 5. 一层与两层 MLP

### 5.1 一层 ReLU MLP

加入一个 16 神经元的隐藏层：

```text
6 → 16 → 2
```

隐藏层使用 ReLU：

```python
hidden_output = np.maximum(hidden_input, 0)
```

反向传播时，隐藏层输入小于等于零的位置梯度置零。当前 notebook 中该版本最终记录为验证准确率 0.77095，Kaggle 分数 0.75119。

这次结果说明：**本地验证提高不保证 Kaggle 提高，增加一层也不必然优于线性模型。**

### 5.2 两层 MLP 与 He 初始化

两层模型结构为：

```text
6 → 16 → 16 → 2
```

使用 He 初始化：

```python
W1 = np.sqrt(2 / input_size) * rng.standard_normal((input_size, 16))
W2 = np.sqrt(2 / 16) * rng.standard_normal((16, 16))
W3 = np.sqrt(2 / 16) * rng.standard_normal((16, 2))
```

He 初始化针对 ReLU 的前向方差传播设计，比简单使用统一的 `0.01 * randn` 更适合当前网络。

六特征两层版本最终 Kaggle 分数为 0.74880。继续训练时出现过训练损失下降、验证准确率下降的现象，说明损失下降不等于泛化持续改善：模型仍可能提高已正确样本的置信度，同时让部分边界样本翻转。

## 6. 两个关键实现错误

实验初期，两层模型曾出现“损失下降但训练、验证准确率都下降”的异常。排查发现两个错误：

### 6.1 第二层 ReLU 使用了第一层掩码

错误写法：

```python
mask2 = hidden1_input <= 0
```

正确写法：

```python
mask2 = hidden2_input <= 0
```

两个隐藏层恰好都是 16 个神经元，因此错误不会触发形状报错，会静默计算错误的梯度。

### 6.2 反向传播引用 Notebook 残留变量

第一层反向传播曾引用上一层模型遗留的 `dhidden_input`，而不是当前网络的 `dhidden2_input`。Jupyter 单元格修改或删除后，旧变量仍可能留在内核内存中，因此代码可能“正常跑完”，实际却在使用旧值。

教训：

- 每一层的前向和反向变量必须对应；
- 重要实验重启内核后完整重跑；
- 每个训练单元显式定义学习率、迭代次数等超参数；
- 参数及时保存，避免只存在内核内存中。

早期两层实验因此作废，最终以修复后的干净重训结果为准。

## 7. 验证集误差分析

没有立即继续堆层数，而是把验证集预测拼回原始表格，增加：

- `pred`：预测类别；
- `prob_true`：模型给真实类别的概率；
- `wrong`：是否预测错误。

然后按 `Pclass × Sex` 分组查看错误率。六特征两层模型的一次审计结果中：

- 一等舱男性错误率约 0.429；
- 三等舱女性错误率约 0.516；
- 其他部分组错误率明显较低。

这一步把“模型还不够好”转化为更具体的问题：**哪些现有人群在现有特征下仍难区分？是否还有未使用的列能提供这些群体内部的信息？**

这里不能只看前几条错误样本就下结论。小样本分组结果只用于提出假设，还需要回到训练数据检查新特征是否有区分度，并在加入后重新检查错误率。

## 8. 从 Name 提取 Title

`Name` 中包含称谓，例如：

```text
Braund, Mr. Owen Harris
Cumings, Mrs. John Bradley (...)
Heikkinen, Miss. Laina
```

用正则表达式提取逗号后、句点前的单词：

```python
train["Title"] = train["Name"].str.extract(r",\s*([A-Za-z]+)\.")
```

训练集中的主要称谓及生还率：

| Title | 人数 | 生还率 |
|---|---:|---:|
| Mr | 517 | 0.1567 |
| Miss | 182 | 0.6978 |
| Mrs | 125 | 0.7920 |
| Master | 40 | 0.5750 |

`Mr` 与 `Master` 都是男性，但生还率差异明显；`Master` 通常能补充男孩身份，而这是 `Sex` 加上经过中位数补齐的 `Age` 不一定能稳定表达的信息。

最终映射：

```python
title_map = {
    "Mr": 0,
    "Miss": 1,
    "Mrs": 2,
    "Master": 3,
    "Mlle": 1,  # Miss 的法语形式
    "Mme": 2,   # Mrs 的法语形式
    "Ms": 1,
}
Title_int = Title.map(title_map).fillna(4)  # 其他稀有称谓归入 Rare
```

于是输入从六列增加到七列：

```text
Pclass, Sex, Age, SibSp, Parch, Fare, Title_int
```

加入 Title 后，验证集的一等舱男性错误率从当前实验中的约 0.429 降至约 0.238；三等舱女性错误率只从约 0.516 降至约 0.484。也就是说，**新特征部分有效，但没有解决所有高错误群体。**

## 9. 最终训练与提交

最终模型：

```text
结构：7 → 16 → 16 → 2
初始化：He
学习率：0.01
迭代：1000
优化：全批量梯度下降
随机种子：42
```

训练输出：

```text
iteration= 500：train=0.81461，val=0.79330
iteration=1000：train=0.82865，val=0.81006
```

生成测试集预测：

```python
hidden1_output = np.maximum(X_test_scaled @ W1 + b1, 0)
hidden2_output = np.maximum(hidden1_output @ W2 + b2, 0)
probs = softmax(hidden2_output @ W3 + b3)
test_pred = np.argmax(probs, axis=1)

submission = pd.DataFrame({
    "PassengerId": test["PassengerId"],
    "Survived": test_pred,
})
submission.to_csv("submissions/mlp2_relu_He_title-v3.csv", index=False)
```

最终 Kaggle Public Score 为 **0.76555**，高于此前三个版本。

## 10. 为什么本地验证分数高于 Kaggle

本地验证准确率 0.81006 与 Kaggle 0.76555 不要求相等，原因包括：

1. 两者是不同人群样本；
2. 本地验证集只有 179 人，少量乘客就会改变个百分点；
3. 迭代次数是根据这条验证曲线的峰值选择的，因此该峰值带有选择偏差，不是完全独立测试；
4. Kaggle Public Score 也只是其公共测试部分的得分，不代表最终全部测试数据。

因此，不把验证峰值当作模型在未知数据上的保证，也不对相邻提交的一两个样本差异作过度解释。

## 11. 当前限制与未做事项

- `Title_int` 被当作 0～4 的数值并标准化，隐含了“称谓之间有大小和等距关系”，这一假设并不成立。更合理的后续方案是独热编码。
- 当前只进行一次固定划分，没有交叉验证，分组错误率会受小样本影响。
- 为保留验证集，提交模型只用 712 条数据训练，没有用全部 891 条数据重训。
- `Cabin`、`Ticket`、家庭组合等方向没有继续展开。
- 没有继续尝试 BatchNorm、独热 Title、其他网络宽度或更多特征，因为本项目以完整走完流程和形成可复现记录为验收，不以继续刷榜为目标。

## 12. 复现

将 Kaggle 的 `train.csv`、`test.csv` 放入 `data/`，在项目根目录运行：

```bash
python src/train_titanic_mlp.py
```

默认配置就是最佳版本。原始实验过程保留在 `notebooks/01_explore.ipynb`，干净复现脚本位于 `src/train_titanic_mlp.py`。
