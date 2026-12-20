# YOLO-GQ 葡萄串品质检测

[English](README.md) · [模型配置](yolo_gq/configs/yolo-gq.yaml) · [数据配置模板](configs/grapes.yaml)

YOLO-GQ 定位葡萄串，并预测**可见损伤、紧实度和基于果皮着色的视觉成熟度**。视觉成熟度只描述着色状态。公开模型采用频域结构，含 20 个顶层模块、3,444,266 个总参数，其中 16 个为固定 DFL 参数。下方复杂度命令使用未融合模型和 Ultralytics THOP 2.0.19，按 640×640、每次乘加两次运算估算，可能遗漏未支持的算子。

## 目录说明

| 路径 | 用途 |
| --- | --- |
| [configs/grapes.yaml](configs/grapes.yaml) | 数据路径与七类定义模板 |
| [configs/train_paper.yaml](configs/train_paper.yaml) | train.py 可读的第 3.6 节训练配置 |
| [scripts/eval_paper_metrics.py](scripts/eval_paper_metrics.py) | 论文指标与配对统计 |
| [yolo_gq/configs/yolo-gq.yaml](yolo_gq/configs/yolo-gq.yaml) | 3.44 M 模型结构 |

## 数据可用性

仓库提供模型实现、类别定义、训练配置和参考评估流程。论文表 1 对应的训练、验证和测试集图像文件名清单见 [splits/](splits/)。原始葡萄园图像和完整标注属于实验室科研资产，不公开托管。非商业学术研究可联系通讯作者申请受控访问，须经机构批准并签订数据使用协议。仓库不提供权重或训练结果。

## 安装与自检

在独立的 Python 3.11 环境中，从仓库根目录运行以下命令。使用 GPU 时，先安装与显卡环境相匹配的 PyTorch 2.7.1 和 torchvision 0.22.1。代码使用 Ultralytics 8.4.56。

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python tests/smoke.py
```

最后一条命令在临时目录生成合成数据，用 CPU 训练一轮，重载权重并执行验证与推理。它用于检查流程，输出的分数没有研究意义。框架首次运行可能会下载字体。需要在仓库以外导入模型时，可执行 `python -m pip install .`。

## 准备数据

把 [grapes.yaml](configs/grapes.yaml) 复制到数据根目录，模板中的相对路径以该文件所在目录为准。图像和标注按同名文件配对，例如 `images/train/001.jpg` 对应 `labels/train/001.txt`。训练、验证和测试集应分开。

```text
data/
  grapes.yaml
  images/{train,val,test}/
  labels/{train,val,test}/
```

| 属性 | 固定类别编号 |
| --- | --- |
| 损伤 | `0 Damaged`、`1 Intact` |
| 紧实度 | `2 Tight`、`3 Loose` |
| 成熟度 | `4 Immature`、`5 Mature`、`6 MediumMaturity` |

**每串葡萄写三行，三行使用相同的框坐标。** 每行五列，依次为类别编号、中心横坐标、中心纵坐标、宽、高。坐标和尺寸按图像宽高归一化。下面三行表示同一串完好、紧实、成熟的葡萄。

```text
1 0.5000 0.5000 0.4200 0.5700
2 0.5000 0.5000 0.4200 0.5700
5 0.5000 0.5000 0.4200 0.5700
```

同图多串时，每串再写一组三行。训练和验证入口会核对类别名称及顺序，请保留模板中的映射。

## 基于第 3.6 节的参考流程

请使用获准的数据准备训练、验证和测试目录。下方流程是按稿件设置补写的参考实现，不是经核实生成论文表格的原始流程。请提供本地可信的 COCO YOLO26n 权重。仅加载键名与形状均匹配的骨干张量，颈部、检测头和未匹配层保留新初始化。优化器为 SGD，学习率线性衰减。验证集 mAP_attr@0.5 用于早停和最佳权重选择。框架检测流程原本忽略 erasing。论文模式新增 torchvision RandomErasing，在归一化后以 0.4 的概率逐张处理训练图像。

表 2、3、5、6 初筛用种子 0。表 4 内部消融、补充验证和表 7 至 9 在同一固定划分上分别使用种子 0 至 4，每次更改种子和运行名称。验证集选模结束后才评估测试集。仓库只提供完整模型。

```bash
python train.py --config configs/train_paper.yaml --data data/grapes.yaml --coco weights/yolo26n.pt --device 0 --seed 0 --name paper0
python scripts/eval_paper_metrics.py eval --weights runs/paper0/weights/best.pt --data data/grapes.yaml --split val --device 0
python scripts/eval_paper_metrics.py eval --weights runs/paper0/weights/best.pt --data data/grapes.yaml --split test --device 0 --output runs/paper0/test.json
python scripts/eval_paper_metrics.py stats local.csv --reference Base --candidate YOLO-GQ --split test --metric mAP_attr@0.5
python -c "from yolo_gq import YOLOGQ; from ultralytics.utils.torch_utils import get_flops; m=YOLOGQ().model.eval(); print(sum(p.numel() for p in m.parameters()), get_flops(m,640))"
```

评估直接使用解码后的七维 Sigmoid 分数。以下候选限制为本实现采用的设置。每图按最高分保留至多 300 个候选框，再保留至多 300 个类别与框的组合，两步的分数下限均为 0.001，不执行 NMS。Box AP 以每框最高分排序，合并同坐标真值框。IoU 从 0.50 至 0.95，步长 0.05，每个阈值分别按置信度降序与同类未占用真值框中 IoU 最高者一对一匹配。AP 用 Ultralytics 插值精度包络计算。只有 P、R、F1 使用稿件工作点（IoU 0.50，置信度 ≥ 0.35）。JSON 提供 AP50、AP75、AP50_95、各类与定位 P/R/F1、七类平均、三属性各自类内平均后的等权平均。数值使用 0 到 1 的比例。`marginalize12` 辅助函数按组内从零开始的编号 `6*d + 3*c + m` 将组合分数边缘求和。

自备 CSV，列名为 `model,seed,split,mAP_attr@0.5`，可用 `--metric` 指定其他指标列。每个模型、种子和划分对应一行，指标取值在 [0,1]。`paired_csv` 函数按种子配对，输出百分数均值、样本标准差、95% t 置信区间，以及以百分点计的配对提升及区间，并计算未校正的双侧配对 t 检验（自由度 4）。差值恒定时 p 值返回空值。

## 通用示例（不加 --config）

```bash
python train.py --data data/grapes.yaml --device 0
python val.py --data data/grapes.yaml --weights runs/train/weights/best.pt --split val --device 0
python val.py --data data/grapes.yaml --weights runs/train/weights/best.pt --split test --device 0
```

默认从头训练 300 轮，批量 64，使用 AdamW、初始学习率 0.001、余弦衰减、随机种子 0、混合精度和图像缓存。按验证集指标选择 `best.pt`，完成选模后再评估测试集。重复运行时框架会自动给目录加编号，请使用训练结束时打印的权重路径。

显存较小时可加 `--batch 4`，内存有限时加 `--no-cache`。CPU 试运行可在训练命令中使用 `--device cpu --batch 2 --epochs 1 --no-cache --no-amp --no-plots`。

验证使用 Ultralytics 官方 `DetectionValidator` 和默认多标签 NMS，结果写入对应目录的 `attributes.json`。文件保留官方类别平均 mAP、逐类 AP50 和 AP50–95，并额外计算三属性等权平均。先对各属性内部的类别求平均，再让三项属性各占三分之一。缺少某个类别时，对应属性和总平均显示为 `null`。这些指标分别评价属性检测，无法据此推算整串葡萄三项属性同时正确的比例。

## 推理

```bash
python predict.py --weights runs/train/weights/best.pt --source data/images/test --device 0 --conf 0.25
```

标注图和预测文本写入 `runs/predict/`。每行包含类别编号、归一化中心坐标、宽、高和置信度。推理保留各类别超过阈值并通过 NMS 的检测，同一串可对应多行，行数可能多于或少于三行。

## 代码入口

[频域模块](yolo_gq/spectral.py) 和 [骨干封装](yolo_gq/blocks.py) 实现 8 个 SQSFEB 模块，结合局部统计、傅里叶变换、品质门控和分支交互。[LCGA](yolo_gq/lcga.py) 提供局部曲率引导注意力，[HFFE](yolo_gq/hffe.py) 用于 4 处特征融合。[检测头](yolo_gq/head.py) 的三个属性分支分别输出 2、2、3 个通道，共享边框回归分支，每条边使用 16 个分布区间。

[模型入口](yolo_gq/model.py) 读取已展开通道数和重复次数的配置，沿用框架的检测损失与验证器。使用 `from yolo_gq import YOLOGQ` 导入，调用 `YOLOGQ()` 构建模型，或用 `YOLOGQ("runs/train/weights/best.pt")` 加载可信权重。为兼容历史权重，代码保留了旧分支名称，实际类别含义以数据模板中的编号为准。

参见[来源说明](NOTICE.md)和[许可证](LICENSE)。
