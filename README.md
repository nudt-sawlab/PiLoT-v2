# PiLoT-v2

PiLoT-v2 根据无人机查询图像以及 DOM/DSM 地图估计相机位姿。程序入口为 `main.py`，便捷运行脚本为 `run_feicuiwan.sh`。

![PiLoT-v2 pipeline overview](figures/pilot-v2-pipeline.png)

图：无人机序列定位结果、方法性能对比及基于 DOM/DSM 的在线地理定位流程。

## 环境配置

当前随项目提供的 LM 预编译扩展适用于 **Linux x86_64、CPython 3.9**。建议使用 NVIDIA GPU 和 CUDA 12.8 版 PyTorch：

- Python 3.9
- PyTorch 2.8.0 + CUDA 12.8，TorchVision 0.23.0 + CUDA 12.8
- NumPy 1.26.4、Rasterio 1.4.3、PyProj 3.6.1
- segmentation-models-pytorch 0.3.4

LM 的实现源码不包含在此项目中；运行时由以下预编译扩展提供。部署时需要保留这些文件，并使用匹配的 Linux/Python 环境：

```text
pixloc/pixlib/geometry/_lm_costs.cpython-39-x86_64-linux-gnu.so
pixloc/pixlib/geometry/_lm_optimization.cpython-39-x86_64-linux-gnu.so
pixloc/pixlib/models/_lm_base_optimizer.cpython-39-x86_64-linux-gnu.so
pixloc/pixlib/models/_lm_learned_optimizer.cpython-39-x86_64-linux-gnu.so
```

Conda 环境安装示例：

```bash
conda create -n pilot-v2 -c conda-forge \
  python=3.9 numpy=1.26.4 rasterio=1.4.3 pyproj=3.6.1 -y
conda activate pilot-v2

pip install torch==2.8.0 torchvision==0.23.0 \
  --index-url https://download.pytorch.org/whl/cu128
pip install segmentation-models-pytorch==0.3.4 omegaconf==2.3.0 \
  opencv-python==4.10.0.84 scipy pyyaml pykalman tqdm pillow
```

确认 CUDA 可用并检查 LM 扩展能否导入：

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.version.cuda)"
python -c "from pixloc.pixlib.geometry.costs import DirectAbsoluteCost2; from pixloc.pixlib.geometry.optimization import optimizer_step; from pixloc.pixlib.models.learned_optimizer import LearnedOptimizer; from pixloc.pixlib.models.base_optimizer import BaseOptimizer; print('LM extensions import OK')"
```

第一条命令应显示 CUDA 可用；第二条命令应正常输出 `LM extensions import OK`。若出现 `.so` 导入错误，先检查 Python 是否为 3.9、系统架构是否为 x86_64，以及 PyTorch/CUDA 环境是否匹配。

## 输入数据和路径

所有路径由 [`configs/feicuiwan_m4t.yaml`](configs/feicuiwan_m4t.yaml) 控制。当前配置使用以下默认目录：

| 配置项 | 当前值 | 用途 |
| --- | --- | --- |
| `default_confs.dataset_path` | `/media/amax/AE0E2AFD0E2ABE69/datasets` | 查询图像和位姿文件的根目录 |
| `default_confs.depth_txt_folder` | `/media/amax/AE0E2AFD0E2ABE69/datasets/depth` | 可选深度文本目录 |
| `default_confs.angle_txt_folder` | `/media/amax/AE0E2AFD0E2ABE69/datasets/angle` | 可选角度文本目录 |
| `map_config.ref_DOM_path` | `/media/amax/AE0E2AFD0E2ABE69/datasets/DSM/0.3/0.3/wgs84dom.tif` | DOM 影像 |
| `map_config.ref_DSM_path` | `/media/amax/AE0E2AFD0E2ABE69/datasets/DSM/0.3/0.3/wgs84dsm.tif` | DSM 高程栅格 |
| `map_config.ref_npy_path` | `/media/amax/AE0E2AFD0E2ABE69/datasets/DSM/0.3/0.3/wgs84npy.npy` | 与 DSM 对齐的 NPY 高程数组 |
| `default_confs.from_render_test.checkpoint` | `/home/amax/Documents/code/zip/pilot-v2/Pilot-v2/checkpoint/model.ckpt` | 模型权重 |
| `default_confs.output_folder` | `outputs` | 运行结果目录；相对路径按项目根目录解析 |

在其他机器运行时，需在 YAML 中把数据、地图和 checkpoint 路径改为该机器上的实际位置。DOM 与 DSM 必须具有相同的 CRS、仿射变换和栅格尺寸；NPY 数组须与 DSM 的尺寸、数据类型和高程值一致，程序会在读取时检查。

每个数据集需按以下结构准备图像和位姿文件：

```text
<dataset_path>/
├── images/<数据集名称>/
│   ├── 0.png
│   ├── 1.png
│   └── ...
└── poses/<数据集名称>.txt
```

图像支持 `.png`、`.jpg`、`.JPG`；文件名主体须为可转成整数的编号，程序按编号排序。位姿文件每行包含图像名和 6 个数值，列顺序为：

```text
图像名 经度 纬度 高程 roll pitch yaw
```

深度和角度文本按图像排序后的顺序逐行读取，文件名应分别为 `<depth_txt_folder>/<数据集名称>.txt` 和 `<angle_txt_folder>/<数据集名称>.txt`：

```text
# 深度文件：每行至少两列，程序读取第二列
图像名 深度值

# 角度文件：每行至少三列，程序读取第二、三列（roll、pitch）
图像名 roll pitch
```

深度和角度文件可以缺省；缺失或有效行数不足时，对应帧会以无深度/角度辅助值继续处理，并输出日志提示。若提供这些文件，其行顺序应与图像编号顺序一致。

## 运行

在项目根目录激活环境后运行当前脚本：

```bash
conda activate pilot-v2
bash run_feicuiwan.sh
```

脚本中的 `target_names` 决定本次运行的数据集名称；该名称还必须在脚本的 `names` 列表中。直接运行单个数据集时，显式传入名称：

```bash
python main.py \
  --config configs/feicuiwan_m4t.yaml \
  --name DJI_20250612182732_0001_V
```

传入的 `--name` 用于选择 `<dataset_path>/images/<name>/` 和 `<dataset_path>/poses/<name>.txt`，也用于命名结果。当前 `main.py` 从位姿文件生成初始位姿；`--init_euler` 和 `--init_trans` 参数虽被命令行接受，但当前实现没有读取这两个参数。

## 输出

当 `output_folder` 为默认的 `outputs` 且运行名称为 `<name>` 时：

```text
outputs/
├── <name>.txt                         # 估计位姿，每行：图像名 lon lat alt roll pitch yaw
├── <name>/
│   └── gt_reset_report.txt            # 位姿重置统计及触发帧记录
└── preprocessed/<name>/               # 运行时中间目录
```

程序启动时会清空并重建 `outputs/<name>/` 和 `outputs/preprocessed/<name>/`；请勿在这两个同名目录中存放需要保留的文件。估计位姿文件 `<name>.txt` 会在运行结束时覆盖写入。运行结束后，程序还会在终端打印与位姿文件对应的定位误差统计。
