# CS5487 备选数据集与官方实现核查

核查日期：2026-11-10。范围为公开数据说明、官方文档和源代码的静态核查；未下载数据、安装依赖或运行实验。下文将来源事实与本项目的设计建议分开。

## 比较结论

| 备选 | 更适合研究的问题 | 单人规模判断 | 主要限制 |
| --- | --- | --- | --- |
| Bike Sharing | 在相同回归模型下，时间编码与交互特征怎样影响共享单车需求估计？ | 小型表格任务，有贴近任务的官方示例；适合优先备选 | 时间划分、天气的可用时点，以及直接泄漏目标的字段须处理 |
| Energy Efficiency | 岭回归及简单非线性特征能否改善建筑冷热负荷估计？ | 数据最小，适合研究最小二乘、正则化和偏差方差 | 数据为模拟建筑配置，不是家庭实测用电；外推结论应受限 |
| Smartphone HAR | PCA 压缩后，线性分类器能否在未见过的人身上保留识别能力？ | 预提取特征可在 CPU 上研究，但理解和分析成本高于前两项 | 必须按受试者划分；561 个信号特征的物理意义较难解释 |

这些可行性判断依据数据规模、方法复杂度和评价要求。

## 1 Bike Sharing

**已核实事实。** UCI 数据描述的是 Capital Bikeshare 在 2011–2012 年的小时／日租赁数量，提供 `hour.csv`、`day.csv`，含时间、天气及用户计数。UCI 当前元数据列 17,389 条、13 个特征；页面明确 `cnt` 包括 `casual` 与 `registered`。无缺失值，当前页面许可为 CC BY 4.0，提供公开下载和 `ucimlrepo` 获取示例。[UCI 数据主页](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset)

**规模差异。** scikit-learn 官方示例使用 OpenML 的 `Bike_Sharing_Demand` 第 2 版，显示 17,379 行、12 个输入字段，与 UCI 页面元数据不同。因此选题阶段应写“约 1.74 万条小时记录”；正式实验时核对实际文件、版本、行数和字段，不能混用两种来源的统计量。[官方示例](https://scikit-learn.org/stable/auto_examples/applications/plot_cyclical_feature_engineering.html)

**建议的最小研究范围。** 固定一个岭回归框架，比较小时的原始数值编码、独热编码以及少量交互项；采用训练期均值作为最简单基线。以 MAE 为主、RMSE 为辅，展示某一连续时段的真实／预测曲线及高峰、平峰、工作日、周末的误差。敏感性分析只改变正则化强度或训练期长度中的一项。对应课程最小二乘、正则化、偏差与方差、特征映射；无需扩展到深度时序网络。

**评价与泄漏控制建议。**

- 用时间顺序安排训练、验证、最终测试；预处理仅在训练部分拟合。官方示例使用 `TimeSeriesSplit`，但示例中的具体折数、间隔和窗口长度不是课程硬性要求。
- 预测 `cnt` 时删除 `casual`、`registered`，不要把记录编号当作业务解释变量。
- 同时刻实测天气不等于提前已知天气。最省成本的定义是“给定时间和天气的需求估计”，如要称为提前预测，则需明确天气预报来源或只采用预测时已知输入。
- 官方示例把目标除以全数据最大值，项目可直接保留租赁次数单位以简化解释，并避免依赖全体目标统计量。

**可复用参考。** 官方 `plot_cyclical_feature_engineering.py` 包含数据读取、时间交叉验证、岭回归、编码比较及误差图；可仅复用相关小段，不必复刻其中样条、Nyström 和梯度提升的全部扩展。源码已静态阅读，许可证标注 BSD-3-Clause。示例使用 scikit-learn、NumPy、Matplotlib，并通过 OpenML 取得 pandas 数据表；初次读取依赖网络。采用 UCI CSV 后需要自行映射列名和类别编码。[GitHub 源文件](https://github.com/scikit-learn/scikit-learn/blob/main/examples/applications/plot_cyclical_feature_engineering.py) · [已读取的原始源码](https://raw.githubusercontent.com/scikit-learn/scikit-learn/main/examples/applications/plot_cyclical_feature_engineering.py)

## 2 Energy Efficiency

**已核实事实。** 该数据用 Ecotect 对 12 种基础建筑形状在不同配置下进行模拟，形成 768 条样本，8 个输入，2 个连续目标（供暖负荷、制冷负荷）。输入包含相对紧凑度、表面积、墙面积、屋顶面积、整体高度、朝向、玻璃面积及玻璃分布。UCI 列无缺失值，提供 `ENB2012_data.xlsx` 和获取 API，当前许可为 CC BY 4.0。[UCI 数据主页](https://archive.ics.uci.edu/dataset/242/energy+efficiency)

**建议的最小研究范围。** 只选供暖或制冷负荷一个目标；比较均值预测、普通最小二乘、岭回归，以及至多一种带二次项的岭回归。以 MAE、RMSE 衡量预测；展示预测散点、残差与数个误差大的建筑配置。以正则化强度或训练样本量作为受控敏感性因素。对应课程最小二乘、MAP／正则化、偏差方差；不必新增深度学习。

**评价与泄漏控制建议。** 标准化和特征变换仅拟合训练数据；朝向及玻璃分布是类别含义，不能无解释地当作等距连续数值。若问的是同类设计空间内的插值，随机划分可以对应这一问题；若宣称推广到未见建筑形状，应按几何配置分组，不能把相同基础形状的不同配置随机混到两侧。分组键与实际组数须读入后核实。模拟结果不应包装成真实住户节电效果或能耗因果关系。

**可复用参考。** scikit-learn 官方 `plot_ols_ridge.py` 展示最小二乘、岭回归、评价和方差解释，依赖 NumPy、Matplotlib 与 scikit-learn，源码标注 BSD-3-Clause。它使用其他数据，属于方法与评价的参考，不能称为可直接运行的 Energy Efficiency 完整项目。[官方示例](https://scikit-learn.org/stable/auto_examples/linear_model/plot_ols_ridge.html) · [已读取的原始源码](https://raw.githubusercontent.com/scikit-learn/scikit-learn/main/examples/linear_model/plot_ols_ridge.py)

## 3 Human Activity Recognition Using Smartphones

**已核实事实。** UCI 描述 30 位受试者腰间佩戴手机、完成六种动作的数据。传感信号按 2.56 秒、50% 重叠窗口处理，共 10,299 条；每条有 561 个预提取时域／频域特征及受试者标识。原划分按受试者分配，70% 受试者用于训练、30% 用于测试；六类包括走路、上楼、下楼、坐、站、躺。UCI 提供约 58.2 MB 数据包，当前许可为 CC BY 4.0。[UCI 数据主页](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)

**建议的最小研究范围。** 使用官方预提取特征，比较标准化后的逻辑回归／线性 SVM，以及相同分类器加 PCA 的结果；不从原始信号重新实现特征提取。研究不同主成分数量下的宏平均 F1、各类召回率、训练时间及特征维度的权衡。定性证据可用坐／站或上／下楼的代表性混淆窗口，结合少量可解释信号特征说明。对应 PCA、逻辑回归、SVM、正则化；不假设保留较多方差必然保留分类信息。

**评价与泄漏控制建议。** 保持官方测试受试者独立；仅在训练受试者内按人分组做验证。随机拆分窗口会混入同一人及相近、重叠信号，不能用来支持未见受试者泛化。标准化和 PCA 都须在每个训练折拟合。[GroupKFold 官方文档](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html)

**可复用参考。** 官方 `plot_digits_pipe.py` 给出 StandardScaler、PCA、LogisticRegression 和 GridSearchCV 的组合，源文件约 85 行、标注 BSD-3-Clause；当前文档版本还使用 Polars 整理结果。示例本身是手写数字任务，必须替换读取与分组验证，并另留最终测试集。其“最佳 CV 分数”不能替代课程项目最终测试结果。[官方示例](https://scikit-learn.org/stable/auto_examples/compose/plot_digits_pipe.html) · [GitHub 源文件](https://github.com/scikit-learn/scikit-learn/blob/main/examples/compose/plot_digits_pipe.py)



## 软件与数据许可

scikit-learn 仓库采用 BSD 3-Clause，复用代码须保留相应版权、许可条件与免责声明。UCI 当前的 CC BY 4.0 标签要求适当署名；数据许可与代码许可分别记录。正式采用时固定实际数据文件、软件版本和引用版本。[scikit-learn 许可证](https://github.com/scikit-learn/scikit-learn/blob/main/COPYING)
