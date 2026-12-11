# DA-CFP 部分数据与实验复现

这份精简包让读者先跑通一部分工作，无需安装原项目的全部依赖。

## 可以复现什么

1. **滚动配准计算**：使用一个真实的六对历史观测窗口，复算两源平移偏移。此项检查公式计算和因果窗口，不将参与估计的六对点当成独立效果评价。
2. **AIS-CV基线**：用Numpy复算六个截止条件下的ADE、FDE、沿航道MAE和横航道MAE。
3. **DA-CFP与共享门控回放**：使用已完成实验的种子3、外层折1检查点，在公开的两艘测试船上回放，自动与原始逐序列指标核对。
4. **从头训练示例**：在公开的4艘训练船上训练，2艘验证船选检查点，最后评价2艘测试船。可分别运行分轴门控和共享门控。

本包包含**8艘船、24个预测决策、117组条件样本**。一个决策在不同截止条件下可以生成多个样本；受历史支持约束，并非所有决策都有六档。保留自然档及10、30、60、120、240 s截止档。

未来查询为决策后`10 < h <= 180 s`范围内的实际AIS报文时刻，不是插值出的规则标签网格。截止档不是预测时长。

## 最简单的运行方式

进入本文件所在文件夹，Python建议使用3.10–3.12：

```bash
python -m pip install -e .
python scripts/run_demo.py
```

只有Numpy也能运行数据校验、历史配准和AIS-CV。运行神经模型再安装：

```bash
python -m pip install -r requirements-model.txt
python scripts/run_demo.py
python -m unittest discover -s tests -v
```

不需要GPU，也不需要原项目里的本地路径、视频、parquet和完整环境。

## 从头训练

```bash
python scripts/train_demo.py --gate axis --seed 3 --epochs 150
python scripts/train_demo.py --gate shared --seed 3 --epochs 150
```

快速检查可改成`--epochs 20`。已有训练目录不会被覆盖；需要重新运行时，用`--output outputs/另一个名称`指定新目录。

训练保留原模型的16维编码状态、32维残差头、AdamW、0.001学习率、0.001 weight decay、batch 32、梯度裁剪1.0和每5轮在内层验证集选点的规则。主配置为λ⊥=1、固定卷积核、R/B/G启用、L附加约束关闭。

**必须区分两件事：**

- 附带的历史检查点来自原完整训练集；这里公开的是其一部分未见过的测试船，可以复核推理与指标。
- 公开子集的从头训练只使用本包数据，因此不会复现原完整训练检查点，也不等于论文的五种子四折主表。

## 数据与公开范围

替换了船舶、决策和样本标识；未包含原始MMSI、绝对经纬度原点、绝对时间戳、原视频、身份映射和第三方Area-I数据。保留相对轨迹、速度、方向和相对时间等物理信息，不能把去标识化等同于彻底不可再识别。

模型特征已由原数据流程生成，配准及坐标转换后的数值沿用原实现。文件格式和各字段含义见[数据格式](docs/DATA_FORMAT.md)；复现范围见[复现边界](docs/REPRODUCTION_SCOPE.md)。

## 结果在哪里

`outputs/baseline/summary.csv`：AIS-CV逐档指标。

`outputs/replay/summary.csv`：DA-CFP和共享门控逐档指标。

`outputs/replay/verification.json`：与历史记录的误差核对。

`outputs/train_*/`：新训练日志、选点、测试指标、权重及运行配置。

`reference/`保留原指标和本地测试记录；不会手改结果去匹配预期。全文实验、稿件和原数据均保持不变。

## 上传前

许可尚待作者确认，详见[许可状态](LICENSE_STATUS.md)。确认后可将本文件夹上传为仓库根目录。**不要上传同级`PRIVATE_BUILD_AUDIT`，也不要将整个投稿材料目录上传。**
