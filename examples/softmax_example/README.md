# Softmax 算子开发示例

本示例展示如何使用 NineToothed 的 **arrange-and-apply** 范式开发高性能 Softmax 算子。

## 核心代码

```python
import ninetoothed
import ninetoothed.language as ntl
from ninetoothed import Symbol, Tensor


def arrangement(input_tensor, output):
    BLOCK_SIZE_K = Symbol("BLOCK_SIZE_K", meta=True)
    input_arranged = input_tensor.tile((1, BLOCK_SIZE_K))
    output_arranged = output.tile((1, BLOCK_SIZE_K))
    return input_arranged, output_arranged


def application(input_block, output_block):
    row_max = ntl.max(input_block, axis=-1, keepdim=True)
    shifted = input_block - row_max
    exp_vals = ntl.exp(shifted)
    sum_exp = ntl.sum(exp_vals, axis=-1, keepdim=True)
    output_block = exp_vals / sum_exp


tensors = (Tensor(2), Tensor(2))
softmax_kernel = ninetoothed.make(arrangement, application, tensors)
```

## 调用方式

```python
import torch

input_tensor = torch.randn(128, 512, dtype=torch.float16, device="cuda")
output = torch.empty_like(input_tensor)
softmax_kernel(input_tensor, output)
```

## 文件说明

| 文件 | 说明 |
|------|------|
| `ninetoothed_implementation.py` | 完整的六阶段开发流程代码 |
| `reference_implementation.py` | PyTorch 参考实现（精度基准） |
| `performance_test.py` | 性能测试脚本 |
| `optimization_log.md` | 优化过程详细记录 |

## 运行方式

```bash
# 运行完整六阶段流程
python ninetoothed_implementation.py

# 运行性能测试
python performance_test.py --shapes 32 64 128 256 512 --plot
```

## 关键设计要点

1. **排布:** `tile((1, BLOCK_SIZE_K))` 沿归约维度分块
2. **应用:** max_subtraction → exp → sum → normalize
3. **自动调优:** `BLOCK_SIZE_K` 使用 `meta=True` 声明
4. **数值稳定性:** 先减去最大值再计算 exp
5. **精度:** 中间计算使用 float32