# NineToothed DSL 开发规范

## 1. 概述

NineToothed 是一门基于 Triton 的领域特定语言（DSL），通过面向张量的元编程（tensor-oriented metaprogramming）抽象掉指针算术和内存访问等底层细节，降低并行编程门槛。开发者可使用少量简洁代码实现高性能计算内核，同时提高代码的可读性和可维护性。

与 Triton 的关系类似 C++ 与 C 的关系——`ninetoothed.language` 下包含几乎所有 `triton.language` 的原语（如 `dot`、`sum` 等），但提供了更高层的张量抽象。

## 2. 核心概念

### 2.1 符号（Symbol）

符号不存储实际数值，仅存储符号或符号表达式，允许编译期符号化数学运算。

```python
from ninetoothed import Symbol

BLOCK_SIZE_M = Symbol("BLOCK_SIZE_M")
BLOCK_SIZE_N = Symbol("BLOCK_SIZE_N")
area = BLOCK_SIZE_M * BLOCK_SIZE_N  # 符号表达式
```

**自动调优符号**（`meta=True`）：`ninetoothed.make` 会自动搜索最优取值。
```python
BLOCK_SIZE = Symbol("BLOCK_SIZE", meta=True)
```

**手动指定符号**（`constexpr=True`）：调用时需显式传值。
```python
BLOCK_SIZE = Symbol("BLOCK_SIZE", constexpr=True)
# 调用：kernel(..., BLOCK_SIZE=1024)
```

### 2.2 符号张量（Tensor）

张量不存储实际数据，仅在 `shape`、`strides` 等成员中存储符号表达式。张量可以嵌套。

```python
from ninetoothed import Tensor

x = Tensor(2)  # 二维张量
x.shape  # (ninetoothed_tensor_0_size_0, ninetoothed_tensor_0_size_1)

y = Tensor(1)  # 一维张量
z = Tensor(shape=(4, 8), dtype=torch.float16)  # 指定 shape 和 dtype
```

### 2.3 面向张量的元编程（元操作）

元操作是编译期对符号张量的操作：

#### tile(shape)
将张量分为指定形状的块，产生双层张量。外层形状为块数量，内层形状为块大小。

```python
BLOCK_SIZE_M = Symbol("BLOCK_SIZE_M")
BLOCK_SIZE_N = Symbol("BLOCK_SIZE_N")

x = Tensor(2)
x_tiled = x.tile((BLOCK_SIZE_M, BLOCK_SIZE_N))

x_tiled.shape       # 外层：(块行数, 块列数)
x_tiled.dtype.shape # 内层：(BLOCK_SIZE_M, BLOCK_SIZE_N)
```

数值化示例：
```python
BLOCK_SIZE_M = 2
BLOCK_SIZE_N = 2
x = Tensor(shape=(4, 8))
x_tiled = x.tile((BLOCK_SIZE_M, BLOCK_SIZE_N))
x_tiled.shape       # (2, 4) —— 2×4=8 个块
x_tiled.dtype.shape # (2, 2) —— 每块 2×2
```

#### expand(shape)
沿指定维度广播扩展。使用 `-1` 表示该维度保持不变。

```python
x_expanded = x_tiled.expand((-1, output_tiled.shape[1]))
```

#### squeeze(dim)
去除指定维度中大小为 1 的维度。

```python
x_squeezed = x_tiled.squeeze(0)  # 去除第 0 维
```

#### permute(dims)
重排维度顺序。

```python
x_permuted = x_tiled.permute((1, 0))
```

## 3. 排布与应用（Arrange-and-Apply）范式

### 3.1 核心思想

- **排布（arrangement）：** 使用元操作对参数张量进行分块/排布，使得各参数张量的分块能够对齐。排布后张量的最外层用于启动并行程序。
- **应用（application）：** 对排布后的每组分块执行实际计算。应用函数中的参数是**分块**而非原始张量。

### 3.2 向量加法示例

```python
import ninetoothed
from ninetoothed import Symbol, Tensor


def arrangement(lhs, rhs, output):
    BLOCK_SIZE = Symbol("BLOCK_SIZE", meta=True)
    return (
        lhs.tile((BLOCK_SIZE,)),
        rhs.tile((BLOCK_SIZE,)),
        output.tile((BLOCK_SIZE,)),
    )


def application(lhs, rhs, output):
    output = lhs + rhs


tensors = (Tensor(1), Tensor(1), Tensor(1))
add_kernel = ninetoothed.make(arrangement, application, tensors)
```

调用：
```python
import torch

lhs = torch.tensor((1, 2, 3), dtype=torch.float16, device="cuda")
rhs = torch.tensor((4, 5, 6), dtype=torch.float16, device="cuda")
output = torch.empty_like(lhs)
add_kernel(lhs, rhs, output)
```

### 3.3 矩阵乘法示例

```python
import ninetoothed
import ninetoothed.language as ntl
from ninetoothed import Symbol, Tensor


def arrangement(lhs, rhs, output):
    BLOCK_SIZE_M = Symbol("BLOCK_SIZE_M", meta=True)
    BLOCK_SIZE_N = Symbol("BLOCK_SIZE_N", meta=True)
    BLOCK_SIZE_K = Symbol("BLOCK_SIZE_K", meta=True)

    # 1. 对 output 基本分块
    output_arranged = output.tile((BLOCK_SIZE_M, BLOCK_SIZE_N))

    # 2. 对 lhs 分块并按 K 维展开
    lhs_arranged = lhs.tile((BLOCK_SIZE_M, BLOCK_SIZE_K))
    lhs_arranged = lhs_arranged.tile((1, -1))
    lhs_arranged = lhs_arranged.expand((-1, output_arranged.shape[1]))
    lhs_arranged.dtype = lhs_arranged.dtype.squeeze(0)

    # 3. 对 rhs 分块并按 K 维展开
    rhs_arranged = rhs.tile((BLOCK_SIZE_K, BLOCK_SIZE_N))
    rhs_arranged = rhs_arranged.tile((-1, 1))
    rhs_arranged = rhs_arranged.expand((output_arranged.shape[0], -1))
    rhs_arranged.dtype = rhs_arranged.dtype.squeeze(1)

    return lhs_arranged, rhs_arranged, output_arranged


def application(lhs, rhs, output):
    accumulator = ntl.zeros(output.shape, dtype=ntl.float32)
    for k in range(lhs.shape[0]):
        accumulator += ntl.dot(lhs[k], rhs[k])
    output = accumulator.to(ntl.float16)


tensors = (Tensor(2), Tensor(2), Tensor(2))
matmul_kernel = ninetoothed.make(arrangement, application, tensors)
```

排布过程详解：
1. `output.tile((M, N))` → 将 output 分成 M×N 的块
2. `lhs.tile((M, K))` → 将 lhs 分成 M×K 的块
3. `lhs.tile((1, -1))` → 将 lhs 每行的 K 维块展开为一维序列
4. `lhs.expand((-1, output.shape[1]))` → 将 lhs 每行块广播到与 output 每列对齐
5. `lhs.dtype.squeeze(0)` → 去除大小为 1 的维度，简化索引

### 3.4 排布检查清单

- [ ] 各参数张量排布后的**最外层形状**是否一致？
- [ ] 需要迭代的维度是否通过二次 tile 正确展开？
- [ ] 大小为 1 的冗余维度是否已 squeeze？
- [ ] `meta=True` 符号是否覆盖所有性能敏感的 BLOCK_SIZE？

## 4. ninetoothed.language 原语

`ninetoothed.language`（简称 `ntl`）包含几乎所有 `triton.language` 原语。

### 4.1 初始化
```python
import ninetoothed.language as ntl

# 零初始化（推荐用于累加器）
acc = ntl.zeros(shape, dtype=ntl.float32)
```

### 4.2 矩阵乘法
```python
result = ntl.dot(a, b)
# a 和 b 必须满足硬件数据类型要求（如 FP16/BF16）
# 累加器可以是 float32
```

### 4.3 规约
```python
total = ntl.sum(x, axis=0)    # 沿指定维度求和
maximum = ntl.max(x, axis=0)  # 沿指定维度求最大值
# 注意：规约后维度可能退化，需处理
```

### 4.4 数学函数（内联）
```python
exp_val = ntl.exp(x)    # 指数函数
sqrt_val = ntl.sqrt(x)  # 平方根
# 内联函数性能优于组合逻辑
```

### 4.5 类型转换
```python
output = accumulator.to(ntl.float16)  # 显式类型转换
output = x.to(ntl.float32)
```

### 4.6 条件选择
```python
result = ntl.where(condition, x, y)  # 避免 Kernel 内分支
```

## 5. 张量成员原语

张量成员原语只能在 application 函数中使用。`offsets`、`shape` 等是相对于应用函数中排布后的张量而言。

### 5.1 需要时可以使用的

| 原语 | 说明 | 示例 |
|------|------|------|
| `dtype` | 数据类型。嵌套张量时 dtype 也是张量 | `x.dtype`, `x.dtype.dtype`, `x.dtype.shape` |
| `offsets(dim=None)` | 偏移量。不带 dim 返回整体偏移（含步长）；带 dim 返回该维度偏移（不含步长） | `x.offsets()`, `x.offsets(dim=0)` |
| `shape` | 各维度大小 | `x.shape[0]`, `x.shape[1]` |

### 5.2 不到万不得已请勿使用的

这些原语涉及具体张量类型（如 strided 张量），使用后内核将无法自动适配新张量类型，且接近直接使用 Triton。

| 原语 | 说明 | 何时使用 |
|------|------|----------|
| `source.data_ptr()` | 源张量数据指针 | 调试或从 Triton 迁移时阶段性使用 |
| `source.stride(dim)` | 源张量指定维度步长 | 仅 strided 张量可用 |

```python
# 通过 source 访问底层信息
ptr = x.source.data_ptr()
s = x.source.stride(dim)
```

> **原则：** 不使用底层原语的内核可在后续自动适配新张量类型。如果必须使用底层原语，那和直接用 Triton 差别不大，需辩证权衡。

## 6. 内核构建与调用

### 6.1 ninetoothed.make

```python
kernel = ninetoothed.make(arrangement, application, tensors)
```

- `arrangement`：排布函数，接收原始张量，返回排布后的张量
- `application`：应用函数，接收排布后的分块，执行计算
- `tensors`：参数张量元组，顺序与 arrangement/application 参数一致

### 6.2 内核调用

```python
# 自动调优（meta=True 符号自动搜索最优值）
kernel(input1, input2, output)

# 手动指定参数（constexpr=True 符号）
kernel(input1, input2, output, BLOCK_SIZE=256)
```

## 7. 最佳实践

### 7.1 排布（arrangement）
1. **先排布 output，再排布输入** — 以 output 的分块形状为基准对齐
2. **合理使用 meta=True** — 所有性能敏感的 BLOCK_SIZE 都应声明为自动调优
3. **避免过度嵌套** — 三层以上张量会显著增加编译复杂度
4. **squeeze 清理冗余维度** — 简化 application 中的索引

### 7.2 应用（application）
1. **累加器使用 float32** — 中间计算用高精度，最终输出转换回目标精度
2. **使用 ntl 内联数学函数** — 性能优于手动组合
3. **避免条件分支** — 使用 `ntl.where` 替代 if-else
4. **循环使用张量 shape** — `for k in range(lhs.shape[0])` 而非硬编码

### 7.3 性能优化
1. **tile 与连续维度对齐** — 确保内存合并访问
2. **BLOCK_SIZE 与向量化对齐** — FP16×8 = 128-bit 对齐
3. **减少临时变量** — 降低寄存器压力
4. **合理 expand 顺序** — 避免不必要的内存放大

## 8. 常见错误与解决方案

### 8.1 排布后最外层形状不一致
**错误：** arrangement 返回的张量最外层形状不同
**解决：** 使用 `expand` 将各张量广播到相同形状

### 8.2 维度访问越界
**错误：** squeeze 后维度减少，但 application 中仍按原维度索引
**解决：** squeeze 后重新确认维度数量

### 8.3 累加器精度不足
**错误：** 使用目标精度（如 FP16）初始化累加器导致精度损失
**解决：** 使用 `ntl.zeros(shape, dtype=ntl.float32)` 初始化

### 8.4 忘记 squeeze 导致索引异常
**错误：** 二次 tile 后产生大小为 1 的维度未清理
**解决：** 在 arrangement 最后对冗余维度 squeeze

### 8.5 meta 与 constexpr 混用
**错误：** 同一符号既声明 meta 又在调用时手动传值
**解决：** 明确选择自动调优（meta）或手动指定（constexpr）