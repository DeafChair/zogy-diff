# zogy-diff

**简体中文** · [English](README.en.md)

规范 **ZOGY** 差分成像（Zackay, Ofek & Gal-Yam 2016）：完整的最优 PSF 测光块，
外加一个保留证据的候选提取器。

实现内容：论文的傅里叶空间公式（Eqs. 13–17）、由线性响应核得到的源噪声修正，
以及多数实现止步于前的几个量：

- score 到通量的转换 `F_S`；
- 最小方差点源通量 `alpha = S / F_S` 及其误差 `alpha_std`（Eqs. 41–43）；
- 可选的通量比不确定度方差项 `V_fratio`。

同时提供 NumPy CPU 与 CuPy GPU 两条路径；CuPy 或 CUDA 设备不可用时 GPU 路径回退
CPU，bootstrap 失败会按组件报告一次，而不是被静默吞掉。

## 安装

```bash
pip install -e .
# 可选
pip install -e ".[gpu]"      # CuPy GPU 路径
pip install -e ".[detect]"   # SEP 星源检测
pip install -e ".[test]"     # pytest
```

Python 3.10+，必需 `numpy` 与 `scipy`。

## 快速开始

```python
import numpy as np
from zogy_diff import canonical_zogy_tile, extract_zogy_candidates

# 已扣背景、已配准的图像（ADU）。PSF stamp 是居中的核，
# 内部会归一化到单位总和。
ref, new = ..., ...
coverage = np.ones_like(ref, dtype=bool)
psf_ref, psf_new = ..., ...
beta = 1.0  # NEW/REF 光度零点比 F_n / F_r

zogy = canonical_zogy_tile(ref, new, coverage, psf_ref, psf_new, beta)

# zogy.D       proper difference image
# zogy.Scorr   源噪声修正后的检测 score
# zogy.alpha   最优 PSF 通量，zogy.alpha_std 是其 1σ 误差

candidates = extract_zogy_candidates(
    score=zogy.Scorr,
    diff=zogy.D,
    ref=ref,
    new=new,
    mask=coverage,
    threshold=8.0,
)
```

`canonical_zogy_tile_auto(...)` 在 GPU 可用且启用时自动选 GPU；
`fit_beta_gamma_zogy(...)` 从图像本身估计通量比与局部 pedestal 差。

## 候选提取：给证据，不给判决

正值的 `SCORE` 局部极大、且高于 `threshold`，是检测器**唯一**要求的东西。
其余全部量——强制孔径的 NEW 支持、NEW−REF 上升、proper-difference 孔径、
点源形态、成对负瓣、伪影掩膜重叠——都会被测量并逐行报告。

默认 `veto_policy="floor"`：即使这些测量与检测不一致，候选仍会返回，
不一致写进 `veto_reasons`、排名降低，由观测者决定。
`veto_policy="legacy"` 恢复历史上的硬拒绝行为，因此这次改动可以用一个字符串
做 A/B 测试和回滚。

数据质量掩膜（饱和、冲激修复、边界、预对齐）是对探测器本身的陈述，所以保持硬性：
这些像素永远不会被提议。线状伪影（卫星/飞机条纹、长条）只是**可疑**，会被报告，
绝不会用来悄悄删除一个源。

## GPU 开关

GPU 路径是可选的。环境变量：

| 变量 | 默认 | 含义 |
|---|---|---|
| `ZOGY_GPU` | `1`（自动） | 总开关 |
| `ZOGY_GPU_ZOGY` | `1` | ZOGY tile FFT 走 CuPy |
| `ZOGY_GPU_BACKGROUND` | `0` | 背景模型走 CuPy |
| `ZOGY_CUDA_ROOT` | 临时目录 | CuPy bootstrap 发布 CUDA DLL 的位置 |

设备或库缺失时每条路径都会回退 CPU；bootstrap 失败按组件报告一次。

## 测试

```bash
pytest
```

覆盖候选策略（floor 与 legacy）、向量化局部 sigma 图对照逐块循环 oracle，
以及 ZOGY 数值。

## 来源

从 MHP/SCANN 瞬变巡天管线抽出。包里不含任何天文台专属配置、凭据或数据；
依赖巡天数据产品的回归 fixture 已刻意排除。

## 引用

若使用本代码，请引用方法论文：

```bibtex
@article{Zackay2016,
  author = {Zackay, Barak and Ofek, Eran O. and Gal-Yam, Avishay},
  title = {Proper Image Subtraction---Optimal Transient Detection, Photometry, and Hypothesis Testing},
  journal = {The Astrophysical Journal},
  volume = {830},
  number = {1},
  pages = {27},
  year = {2016},
  doi = {10.3847/0004-637X/830/1/27}
}
```

## 许可证

MIT，见 [LICENSE](LICENSE)。
