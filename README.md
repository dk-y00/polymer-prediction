# 基于多模型集成的聚合物五项物性预测

本项目是 AI for Science 课程作业，复现 [NeurIPS Open Polymer Prediction 2025](https://www.kaggle.com/competitions/neurips-open-polymer-prediction-2025/overview) 的赛后提交。输入是聚合物重复单元的 SMILES，输出为玻璃化转变温度 Tg、自由体积分数 FFV、热导率 Tc、密度 Density 和回转半径 Rg。

## 复现目标

| 方案 | 本地五折 OOF wMAE | Kaggle 公榜 | Kaggle 私榜 |
| --- | ---: | ---: | ---: |
| 深度模型 V5，校准 Tg | 0.02599 | 0.06573 | 0.08276 |
| 分子指纹，脚本 V5 对应提交 V8 | 0.02108 | 0.06809 | 0.08922 |
| 分子描述符，五折 LightGBM | 0.02119 | 0.06841 | 0.09386 |
| 三路集成 V2 | **0.02272** | **0.06092** | **0.07820** |

表中 OOF 按团队固定五折重算，使用全部 7,973 个样本的折外预测和已知标签。深度模型原始 OOF 为 0.02349，指纹校准前为 0.02107。集成保留原始 Tg 时为 0.02022。指纹路线的代码文件名沿用 V5，组内 Kaggle 提交编号为 V8。原汇报记录的指纹 0.02165 缺少对应逐行预测，表格采用可复算的版本。

Kaggle 分数来自截止日期后的 Late Submission。集成私榜 wMAE 较校准后的深度模型下降 5.51%。历史名次按分数对照，正式榜单排名由比赛主办方确定。权重搜索和模型选择参考过同一套折外预测，OOF 用于本地诊断。

## 1. 准备环境和数据

使用 Python 3.13。若已下载 `polymer-prediction.zip`，先解压并进入 `polymer-prediction/`，跳过前两条 Git 命令。以下命令使用 Windows PowerShell。Linux 或 macOS 使用 `python3.13 -m venv .venv` 和 `source .venv/bin/activate`。

```powershell
git clone https://github.com/dk-y00/polymer-prediction.git
cd polymer-prediction
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

主依赖固定为 NumPy 2.4.4、Pandas 2.3.3、SciPy 1.16.3、scikit-learn 1.9.0、LightGBM 4.7.0 和 RDKit 2025.3.3。深度模型训练和推理还需要 PyTorch 与 Transformers，使用 `python -m pip install -r requirements-deep.txt`。GPU 运行时先按 [PyTorch 安装说明](https://pytorch.org/get-started/locally/) 选择匹配的 CUDA 版本。原实验在 Kaggle 双 T4 环境完成。

在 [Kaggle 比赛页面](https://www.kaggle.com/competitions/neurips-open-polymer-prediction-2025/data) 接受规则并下载比赛数据，解压到项目根目录中的 `neurips-open-polymer-prediction-2025/`。保留 `train.csv`、`test.csv`、`sample_submission.csv` 和 `train_supplement/`。指纹路线使用补充文件 `dataset1.csv`、`dataset3.csv`、`dataset4.csv`。仓库只包含代码、通用配置和说明。

## 2. 清洗与五折验证

```powershell
python -m polymer_common prepare --folds 5 --seed 42
python -m polymer_common prepare-test
python audit/verify_data.py
python -m unittest polymer_common.test_common molecular_descriptors.test_descriptors -v
```

`polymer_common/prepared/` 存放经过规范化的 SMILES、固定折号和数据摘要。校验程序检查数据和关键代码的 SHA-256、样本 ID、折号和结构组。正确结果为 7,973 行、7,929 个结构组，五折依次包含 1,595、1,595、1,595、1,594、1,594 条验证记录。结构组按连接关系划分，立体异构体同折。原始缺失标签保持为空。可用 `python audit/verify_data.py --structure-audit` 复查跨折近邻。

## 3. 三路训练和折外评分

用原训练 Notebook 的 `results/deep_v2_first_run/oof.csv` 放入 `results/deep/oof.csv` 可跳过深度模型训练。若要从头训练，首次运行需获取公开的 [CodeBERTa-small-v1](https://huggingface.co/huggingface/CodeBERTa-small-v1) 预训练模型。若已经下载模型，把 `--backbone` 指向本地目录，并加 `--offline`。

```powershell
python deep_route/train_smiles_bert.py --prepared polymer_common/prepared --out results/deep --backbone huggingface/CodeBERTa-small-v1 --folds all --epochs 8 --batch-size 32 --max-len 192 --num-workers 0 --aug-factor 3 --aug-pool 12 --tta 8 --loss-weighting equal --lr 0.00003 --patience 2 --seed 42 --save-models results/deep/models
python fingerprint_oof.py --jobs 4
python reproduce.py descriptor-oof
python reproduce.py oof
```

指纹路线按训练折拟合核回归和树模型，排除与验证折同组的补充结构。描述符路线使用 `ensemble_config.json` 中固定的特征、参数和轮数，按物性分别拟合。深度模型使用共享编码器和五项回归输出，训练时屏蔽缺失标签。主要随机种子为 42，原始 RDKit 随机 SMILES 枚举未显式传递种子，重新训练和推理可能有波动。

`results/oof/ensemble_metrics.json` 中的 `scores.ensemble_v2.pooled.wmae` 是合并五折后的分数。评分时只统计有真实标签的项，按比赛公式使用训练集值域和当前标签数。也可单独复算一份预测。

```powershell
python -m polymer_common score --predictions results/oof/ensemble_v2_oof.csv --output results/oof/check.json
```

**数值复现说明**。原始描述符特征表使用 NumPy 2.3.5。在不同数值库中，少数分子的 AvgIpc 会变化。原团队使用了 62 个训练样本的修正记录。公开代码直接重新计算描述符，在当前环境重算的 OOF 为 0.02118。若有原始训练描述符表 `PolymerProject/molecular_descriptors/outputs/train_descriptors.csv`，将其复制到本地 `results/train_descriptors.csv`，执行以下命令可复现原始 OOF 0.02119。若只有原始私有配置，可将 `三路集成V2_五折验证/ensemble_config.json` 复制为 `results/reference_config.json`，用 `--reference-config results/reference_config.json` 恢复 62 个 AvgIpc 取值。

```powershell
python reproduce.py descriptor-oof --train-features results/train_descriptors.csv
python reproduce.py oof
```

## 4. 预测与融合

复现包中没有权重。请使用原训练输出或按第 3 节自行训练。将自己的五折模型目录放在 `results/deep/models/` 下，含 `fold0.pt` 至 `fold4.pt` 及 `backbone/config.json`、`backbone/tokenizer.json`、`backbone/tokenizer_config.json`。模型目录也可用 `--models` 指定。只加载自己训练或来源可靠的权重。

```powershell
python reproduce.py all --models results/deep/models
```

使用原始特征表时加 `--train-features results/train_descriptors.csv`，使用 AvgIpc 修正时加 `--reference-config results/reference_config.json`。分步运行可用 `python reproduce.py deep`、`python reproduce.py fingerprint`、`python reproduce.py descriptor` 和 `python reproduce.py blend`。最终输出为 `results/inference/submission.csv`，按测试 ID 排序并校验五项结果。下载的本地测试文件只有 3 行，用来检查格式。私榜评分需要 Kaggle 提供隐藏测试集。

| 物性 | 深度模型 | 指纹 | 描述符 |
| --- | ---: | ---: | ---: |
| Tg | 100% | 0% | 0% |
| FFV | 0% | 90% | 10% |
| Tc | 0% | 70% | 30% |
| Density | 0% | 40% | 60% |
| Rg | 0% | 15% | 85% |

除 Tg 外，四项按预测值加权。每次用四折的折外预测搜索 0% 至 100% 的指纹占比，步长 10 个百分点，留一折检验，轮换五次。Rg 的指纹权重在 10% 和 20% 之间，取中点 15%。Tg 采用深度模型，在五折推理平均后按冠军公开公式加上 `0.5644 × 预测标准差`，样本标准差使用 `ddof=1`。原公式曾参考公榜反馈，团队在赛后复现中采用该公式，并参考榜单反馈选择方案。

## 5. 在 Kaggle 复现

1. 导入 [集成 Notebook](notebooks/kaggle_ensemble.ipynb)，挂载比赛数据，并将本目录的源文件作为一份代码数据集挂载。若需要对照原实验，可将私有修正表命名为 `reference_config.json`，放在自己的输入目录中。
2. 挂载自己的深度训练 Notebook 输出，其中包括五折权重和分词器。适用于已经准备好输入目录的 [训练 Notebook](notebooks/kaggle_training_v5.ipynb)。若自行训练，使用带 `deep_route/`、`polymer_common/prepared/` 及比赛数据的个人输入，首次获取预训练模型时开启网络。
3. 如运行环境没有 RDKit 2025.3.3，先用 [依赖准备 Notebook](notebooks/kaggle_rdkit_offline_wheel.ipynb) 生成与 Python 版本匹配的 Linux wheel，再挂载其输出。
4. 选择 GPU T4 × 2，关闭网络，运行全部单元。输出为 `/kaggle/working/submission.csv`。原团队的 [最终版本](https://www.kaggle.com/code/dky001/polymer-three-route-ensemble-v1?scriptVersionId=387747691) 和 [训练输出](https://www.kaggle.com/code/dky001/notebook877eb3f9e7/output?scriptVersionId=384392101) 需要对应的访问权限。新 Notebook 可使用自行训练的权重。

## 6. 规则与 AI 使用说明

- [比赛规则](https://www.kaggle.com/competitions/neurips-open-polymer-prediction-2025/rules) 的 Competition Data 与 Submission Code Requirements 条款适用于本次复现。原始数据、逐行预测、训练样本修正表、模型权重与访问凭据留在个人运行环境中。
- 训练、特征选择和校准均未使用隐藏测试标签。相同连接结构没有跨折。结构相近的样本仍可能跨折，模型选择也使用过验证结果。分数仅代表当前实验与赛后提交。
- 使用 ChatGPT 讨论模型设计、结果解释和答辩表达。使用 Codex 辅助代码开发、调试、五折核验和汇报制作。ImageGen 用于研究背景及分子示意图。小组成员负责确认研究方案与复核实验。
- 参考 [冠军赛后方案](https://www.kaggle.com/competitions/neurips-open-polymer-prediction-2025/writeups/1st-place-solution) 的 Tg 校准方法和 [主办方赛后报告](https://arxiv.org/html/2512.08896v1) 的评分公式、标签分布及误差讨论。团队代码以 [MIT 许可证](LICENSE.txt) 公开。预训练模型和依赖遵循各自的许可条款。