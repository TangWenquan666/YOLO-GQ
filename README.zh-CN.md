# YOLO-GQ 葡萄串品质检测

[English](README.md) · [模型配置](yolo_gq/configs/yolo-gq.yaml) · [数据配置模板](configs/grapes.yaml)

本项目的核心是**葡萄串多属性检测**：YOLO-GQ 定位葡萄串，并同时预测可见损伤、果串紧实度和基于果皮着色的视觉成熟度。视觉成熟度仅描述可见着色状态，不作为采收成熟度的判据。仓库提供频域版 YOLO-GQ 模型，包含 20 个顶层模块和 3,444,266 个参数。训练、验证和推理入口使用 `imgsz=640`；独立命令行流程默认不复现论文完整的五折实验方案。仓库不含数据集或预训练权重，请自行准备。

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

## 训练与验证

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
