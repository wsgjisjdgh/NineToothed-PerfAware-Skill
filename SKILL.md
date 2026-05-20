# NineToothed 性能感知算子开发助手 Skill (NineToothed-PerfAware-Skill)

## 1. 目标与定位

本 Skill 旨在指导 AI 智能体在 **NineToothed** 框架下，从 CPU 参考实现（PyTorch/NumPy）到高性能 NineToothed Kernel 的全流程开发与优化。

NineToothed 是一门基于 Triton 的领域特定语言（DSL），通过**面向张量的元编程**（tensor-oriented metaprogramming）抽象掉指针算术和内存访问等底层细节。AI 必须掌握其**排布与应用（arrange-and-apply）范式**，正确使用符号张量、元操作和 `ninetoothed.language` 原语，交付生产级算子实现。

**核心价值主张：**
- 解决 AI 智能体在算子开发中缺乏性能意识的问题
- 利用 NineToothed 的 arrange-and-apply 范式降低并行编程门槛
- 建立防死循环机制，防止陷入错误修复的无限循环
- 支持 CUDA/MACA 生态的深度访存与并发优化

## 2. NineToothed 核心编程模型（AI 必须掌握）

### 2.1 符号（Symbol）

符号不存储实际数值，仅存储符号或符号表达式，允许编译期符号化数学运算。

```python
from ninetoothed import Symbol

BLOCK_SIZE_M = Symbol("BLOCK_SIZE_M")
BLOCK_SIZE_N = Symbol("BLOCK_SIZE_N")
area = BLOCK_SIZE_M * BLOCK_SIZE_N  # 符号表达式，非实际数值
```

**自动调优符号：** 使用 `meta=True` 声明时，`ninetoothed.make` 会自动搜索最优取值：
```python
BLOCK_SIZE = Symbol("BLOCK_SIZE", meta=True)
```

**手动指定符号：** 使用 `constexpr=True` 声明时，调用时需显式传值：
```python
BLOCK_SIZE = Symbol("BLOCK_SIZE", constexpr=True)
# 调用时：kernel(..., BLOCK_SIZE=1024)
```

### 2.2 符号张量（Tensor）

九齿中的张量不存储实际数据，仅在 `shape`、`strides` 等成员中存储符号表达式。张量可以嵌套——一个张量的元素也可以是张量。

```python
from ninetoothed import Tensor

x = Tensor(2)  # 二维张量（矩阵）
x.shape  # (ninetoothed_tensor_0_size_0, ninetoothed_tensor_0_size_1)
```

### 2.3 面向张量的元编程（元操作）

元操作是编译期对符号张量的操作，包括：

- **`tile(shape)`** — 将张量分为指定形状的块，产生双层张量
- **`expand(shape)`** — 沿指定维度广播扩展
- **`squeeze(dim)`** — 去除大小为 1 的维度
- **`permute(dims)`** — 重排维度顺序

```python
BLOCK_SIZE_M = Symbol("BLOCK_SIZE_M")
BLOCK_SIZE_N = Symbol("BLOCK_SIZE_N")

x = Tensor(2)
x_tiled = x.tile((BLOCK_SIZE_M, BLOCK_SIZE_N))
# x_tiled.shape: 外层形状（块的数量）
# x_tiled.dtype.shape: (BLOCK_SIZE_M, BLOCK_SIZE_N)（每个块的形状）
```

### 2.4 排布与应用（Arrange-and-Apply）范式

**排布（arrangement）：** 使用元操作对参数张量进行分块/排布，使得各参数张量的分块能够对齐。排布后张量的最外层被用于启动并行程序。

**应用（application）：** 对排布后的每组分块执行实际计算。应用函数中的参数是**分块**而非原始张量。

```python
import ninetoothed
from ninetoothed import Symbol, Tensor

def arrangement(lhs, rhs, output):
    BLOCK_SIZE = Symbol("BLOCK_SIZE", meta=True)
    return lhs.tile((BLOCK_SIZE,)), rhs.tile((BLOCK_SIZE,)), output.tile((BLOCK_SIZE,))

def application(lhs, rhs, output):
    # lhs, rhs, output 均为形状 (BLOCK_SIZE,) 的分块
    output = lhs + rhs

tensors = (Tensor(1), Tensor(1), Tensor(1))
add_kernel = ninetoothed.make(arrangement, application, tensors)
```

**调用方式：**
```python
import torch
lhs = torch.tensor((1, 2, 3), dtype=torch.float16, device="cuda")
rhs = torch.tensor((4, 5, 6), dtype=torch.float16, device="cuda")
output = torch.empty_like(lhs)
add_kernel(lhs, rhs, output)
```

### 2.5 索引与迭代

排布后产生的多层张量可以在应用函数中被索引和迭代。三层及以上张量中，只有最外层用于并行启动，内层可在应用函数中通过索引访问。

```python
def application(lhs, rhs, output):
    # lhs 和 rhs 是三层张量（经过二次 tile）
    # lhs[k] 访问第 k 个行分块，rhs[k] 访问第 k 个列分块
    accumulator = ntl.zeros(output.shape, dtype=ntl.float32)
    for k in range(lhs.shape[0]):
        accumulator += ntl.dot(lhs[k], rhs[k])
    output = accumulator.to(ntl.float16)
```

## 3. 严格的六阶段工作流

任何情况下，AI 必须严格执行以下六个阶段，不得跳过或合并。

```
[阶段 1: 算法分析] -> [阶段 2: 排布与应用设计] -> [阶段 3: 参数空间定义]
                                                              |
[阶段 6: 报告输出] <- [阶段 5: 性能迭代优化] <- [阶段 4: 精度验证闭环]
```

### 阶段 1：算法分析与特征提取

**输入唯一性：** 必须以用户提供的 PyTorch/NumPy 代码作为唯一的精度和逻辑基准。

**算子特征提取：**
1. **算子类型识别：**
   - 逐元素/广播类：如 `add`、`gelu`、`silu` 等——排布简单，通常一次 tile 即可
   - 归约/分块类：如 `softmax`、`layer_norm` 等——需要二次 tile + 迭代归约维度
   - 布局敏感类：带有非连续输入、步长（stride）或偏移量（offset）——需关注 `offsets` 和 `stride` 原语
   - 矩阵乘法类：如 `matmul`、`bmm` 等——需要 tile + expand + squeeze 的复杂排布

2. **排布策略分析：**
   - 确定各参数张量需要几层 tile
   - 确定 expand/squeeze/permute 的维度关系
   - 确保排布后各参数张量的最外层形状一致

3. **计算访存比分析：**
   - 计算 Operational Intensity = FLOPs / Bytes_transferred
   - 判断是内存受限型（Memory-bound）还是计算受限型（Compute-bound）
   - 识别性能瓶颈所在

**输出要求：** 生成《算子特征分析报告》，包含算子类型、排布策略、访存模式、性能瓶颈预判。

### 阶段 2：编写初始 NineToothed Kernel

**核心原则：** 正确性优先，性能次之。严格遵循 arrange-and-apply 范式。

**实现要求：**
1. **排布函数（arrangement）：**
   - 使用 `Symbol("BLOCK_SIZE_X", meta=True)` 声明分块参数
   - 正确使用 `tile`、`expand`、`squeeze`、`permute` 等元操作
   - 确保排布后各参数张量的最外层形状一致

2. **应用函数（application）：**
   - 参数是分块而非原始张量
   - 正确使用 `ntl` 原语（`ntl.zeros`、`ntl.dot`、`ntl.sum` 等）
   - 使用 `x.shape`、`x.offsets` 等张量成员访问分块信息
   - 需要累加器时使用 `ntl.zeros(shape, dtype=ntl.float32)` 初始化

3. **内核整合：**
   - 使用 `ninetoothed.make(arrangement, application, tensors)` 生成内核
   - 正确传入参数张量的元组

4. **边界保护：**
   - 利用 NineToothed 的自动边界处理机制
   - 对非对齐尺寸验证分块不会越界

**输出要求：** 生成可运行的初始 Kernel 代码，包含完整的 arrangement 和 application。

### 阶段 3：定义参数搜索空间

**利用 NineToothed 的 `meta=True` 自动调优机制：**

1. **分块大小（Tile Size）：**
   - 所有 `Symbol("BLOCK_SIZE_X", meta=True)` 声明的符号将参与自动搜索
   - 推荐的 BLOCK_SIZE 范围：[32, 64, 128, 256, 512]
   - 对于矩阵乘法，BLOCK_SIZE_M/N/K 可独立搜索

2. **手动调优辅助（`constexpr=True`）：**
   - 调试阶段可使用 `constexpr=True` 手动指定参数
   - 调用方式：`kernel(..., BLOCK_SIZE=128)`

3. **搜索空间约束：**
   - BLOCK_SIZE 应与数据类型对齐：FP16 使用 128-bit 对齐意味着 BLOCK_SIZE 应为 8 的倍数
   - 避免过小的 BLOCK_SIZE 导致占用率不足
   - 避免过大的 BLOCK_SIZE 导致寄存器溢出

**输出要求：** 记录搜索空间设计，包含 BLOCK_SIZE 的推荐范围与约束条件。

### 阶段 4：精度验证闭环

**以 CPU 输出为 Ground Truth，进行多维度精度比对。**

**数据类型容差标准：**

| 数据类型 | rtol (相对容差) | atol (绝对容差) | 说明 |
|----------|----------------|----------------|------|
| float32  | 1e-5           | 1e-5           | 标准单精度 |
| float16  | 1e-3           | 1e-3           | 混合精度常用 |
| bfloat16 | 1e-2           | 1e-2           | 允许动态范围大但精度稍低 |
| int32/int64 | 0            | 0              | 必须 100% 精确匹配 |

**四项硬性检查：**
1. `torch.allclose` 在上述容差范围内返回 True
2. 输出 Tensor 中绝对不允许出现 NaN（除非输入包含 NaN）
3. 输出 Tensor 中绝对不允许出现 Inf（除非溢出属于预期行为）
4. 必须覆盖边界情况测试：极小矩阵、大跨步矩阵、非对齐 Size

**验证流程：**
1. 运行 `scripts/run_correctness.py` 脚本
2. 生成精度验证报告
3. 如果失败，进入错误诊断流程（见第 5 节）
4. 如果通过，进入阶段 5

**输出要求：** 生成精度验证报告，包含通过/失败状态和详细比对结果。

### 阶段 5：性能迭代优化

**在精度通过后，性能优化子 Agent 必须严格按顺序逐项评估以下 6 种低级别优化策略，并显式标注 [已评估] 或 [不适用及原因]：**

| 优先级 | 优化策略 | NineToothed 具体执行手段 |
|--------|----------|-------------------------|
| 1 | 内存合并访问 (Coalesced Access) | 检查 arrangement 中 tile 的最内层维度是否与张量的连续维度对齐。确保相邻线程访问相邻内存地址。 |
| 2 | 向量化加载与存储 (Vectorization) | 确保 BLOCK_SIZE 与数据类型大小的乘积满足最大向量化位宽（如 FP16×8 = 128-bit）。通过 `Symbol` 合理设置 `meta=True` 的 BLOCK_SIZE。 |
| 3 | 减少共享内存银行冲突 | 在多维矩阵转置或非连续访存时，通过 arrangement 中的 `permute` 或 `tile` 顺序调整来避免 Bank Conflict。 |
| 4 | 软件流水线与异步访存优化 | 利用 Triton 底层的异步拷贝指令（cp.async），通过合理安排 application 中的计算顺序使数据加载与计算重叠。 |
| 5 | 寄存器压力调节 | 若编译报告显示 Spills 到 Local Memory，通过减小 BLOCK_SIZE 或调整 application 中的临时变量数量来释放寄存器压力。 |
| 6 | 指令级并行与内联数学函数 | 使用 `ntl` 中的内联数学函数（如 `ntl.exp`、`ntl.sqrt`）代替复杂组合逻辑；减少 application 内部的条件分支判断。 |

**优化迭代流程：**
1. 运行 `scripts/run_benchmark.sh` 获取基线性能
2. 按优先级逐项评估优化策略
3. 应用优化并重新验证精度
4. 记录性能提升百分比
5. 重复直到满足终止条件

**输出要求：** 生成优化策略评估记录，包含每项策略的评估结果和性能影响。

### 阶段 6：输出标准报告

**编译并运行 Benchmark，输出包含以下要素的最终报告：**

1. **代码产物：** 完整的 NineToothed Kernel 源码（arrangement + application + ninetoothed.make）
2. **收敛日志：** Auto-tune 选出的最佳 BLOCK_SIZE 参数组合
3. **性能对比：** 与 PyTorch 默认实现（或 Eager 模式）的 Speedup 倍数对比表格
4. **优化策略记录：** 阶段 5 中 6 项策略的评估及修改结论
5. **精度验证结果：** 完整的精度验证报告
6. **已知限制：** 当前实现的边界条件和限制

**报告格式要求：**
- 使用 Markdown 格式
- 包含代码块、表格和图表（如适用）
- 提供可复现的完整命令序列

## 4. 循环终止条件

AI 助手在迭代优化时，满足以下任一条件必须立即终止循环并交付当前最优版本：

1. **精度失败熔断：** 连续 3 次精度验证未通过 → 停止优化，判定为逻辑缺陷，回溯至阶段 2。
2. **性能优化饱和：** 连续 3 次性能优化尝试带来的吞吐量提升幅度 < 3% → 判定硬件潜力已耗尽，接受当前最优解。
3. **最大迭代限制：** 达到最大迭代次数（硬性限制 12 次） → 输出当前最优结果并记录未完成的优化猜想。
4. **AOT 编译失败：** 连续 2 次编译失败 → 停止优化，输出编译错误日志和配置建议。

## 5. NineToothed 原语与操作规范

### 5.1 核心 API

```python
import ninetoothed
from ninetoothed import Symbol, Tensor
import ninetoothed.language as ntl

# 创建自动调优符号
BLOCK_SIZE = Symbol("BLOCK_SIZE", meta=True)

# 创建手动指定符号
BLOCK_SIZE = Symbol("BLOCK_SIZE", constexpr=True)

# 创建张量
x = Tensor(2)       # 二维张量
y = Tensor(1)       # 一维张量

# 生成内核
kernel = ninetoothed.make(arrangement, application, tensors)

# 调用内核
kernel(input_tensor, output_tensor)
kernel(input_tensor, output_tensor, BLOCK_SIZE=256)  # 手动指定参数
```

### 5.2 元操作（编译期操作）

```python
# tile：分块
x_tiled = x.tile((BLOCK_SIZE_M, BLOCK_SIZE_N))
# x_tiled.shape     -> 外层形状（块数量）
# x_tiled.dtype.shape -> (BLOCK_SIZE_M, BLOCK_SIZE_N)

# expand：广播扩展
x_expanded = x_tiled.expand((-1, output_tiled.shape[1]))

# squeeze：去除大小为1的维度
x_squeezed = x_tiled.squeeze(0)

# permute：维度重排
x_permuted = x_tiled.permute((1, 0))
```

### 5.3 ninetoothed.language 原语

`ninetoothed.language`（简称 `ntl`）包含几乎所有 `triton.language` 的原语：

```python
import ninetoothed.language as ntl

# 初始化
acc = ntl.zeros(shape, dtype=ntl.float32)

# 矩阵乘法
result = ntl.dot(a, b)  # a, b 需满足硬件数据类型要求，累加器可用 float32

# 规约
total = ntl.sum(x, axis=0)   # 注意规约后维度退化处理
maximum = ntl.max(x, axis=0)

# 数学函数（内联，性能优于组合逻辑）
exp_val = ntl.exp(x)
sqrt_val = ntl.sqrt(x)

# 类型转换
output = accumulator.to(ntl.float16)

# 条件选择（避免 Kernel 内分支）
result = ntl.where(condition, x, y)
```

### 5.4 张量成员原语（应用函数中使用）

**需要时可以使用的：**

| 原语 | 说明 | 示例 |
|------|------|------|
| `dtype` | 数据类型（嵌套张量时 dtype 也是张量） | `x.dtype`, `x.dtype.dtype`, `x.dtype.shape` |
| `offsets(dim=None)` | 偏移量。不带 dim 时返回整体偏移（含步长）；带 dim 时返回该维度偏移（不含步长） | `x.offsets()`, `x.offsets(dim=0)` |
| `shape` | 各维度大小 | `x.shape[0]`, `x.shape[1]` |

**不到万不得已请勿使用的**（底层操作，破坏九齿抽象）：

| 原语 | 说明 | 何时使用 |
|------|------|----------|
| `source.data_ptr()` | 源张量数据指针 | 调试或从 Triton 迁移时阶段性使用 |
| `source.stride(dim)` | 源张量指定维度步长 | 仅 strided 张量可用，调试/迁移时使用 |

> **重要：** 不使用底层原语的内核可在后续自动适配新张量类型；使用底层原语则退化为接近 Triton 的写法。凡事辩证看待。

### 5.5 arrangement 函数编写规范

```python
def arrangement(lhs, rhs, output):
    # 1. 声明自动调优符号
    BLOCK_SIZE_M = Symbol("BLOCK_SIZE_M", meta=True)
    BLOCK_SIZE_N = Symbol("BLOCK_SIZE_N", meta=True)
    BLOCK_SIZE_K = Symbol("BLOCK_SIZE_K", meta=True)

    # 2. 对 output 进行基本分块
    output_arranged = output.tile((BLOCK_SIZE_M, BLOCK_SIZE_N))

    # 3. 对输入进行分块 + 对齐（以矩阵乘法为例）
    lhs_arranged = lhs.tile((BLOCK_SIZE_M, BLOCK_SIZE_K))
    lhs_arranged = lhs_arranged.tile((1, -1))           # 二次 tile 按 K 维展开
    lhs_arranged = lhs_arranged.expand((-1, output_arranged.shape[1]))  # 广播对齐
    lhs_arranged.dtype = lhs_arranged.dtype.squeeze(0)  # 去除大小为1的维度

    rhs_arranged = rhs.tile((BLOCK_SIZE_K, BLOCK_SIZE_N))
    rhs_arranged = rhs_arranged.tile((-1, 1))
    rhs_arranged = rhs_arranged.expand((output_arranged.shape[0], -1))
    rhs_arranged.dtype = rhs_arranged.dtype.squeeze(1)

    return lhs_arranged, rhs_arranged, output_arranged
```

**排布检查清单：**
- [ ] 各参数张量排布后的最外层形状是否一致？
- [ ] 需要迭代的维度是否通过二次 tile 正确展开？
- [ ] 大小为 1 的冗余维度是否已 squeeze？
- [ ] `meta=True` 符号是否覆盖所有性能敏感的 BLOCK_SIZE？

### 5.6 application 函数编写规范

```python
def application(lhs, rhs, output):
    # 1. 初始化累加器（使用 ntl.zeros，float32 保证精度）
    accumulator = ntl.zeros(output.shape, dtype=ntl.float32)

    # 2. 迭代归约维度
    for k in range(lhs.shape[0]):
        accumulator += ntl.dot(lhs[k], rhs[k])

    # 3. 类型转换后写入 output
    output = accumulator.to(output.dtype)
```

**应用函数检查清单：**
- [ ] 累加器是否使用 `ntl.float32` 初始化？
- [ ] 归约循环是否使用 `lhs.shape[0]`（而非硬编码数值）？
- [ ] 是否避免了不必要的条件分支？
- [ ] 最终输出是否正确转换回目标精度？

## 6. 调试与错误处理

### 6.1 精度验证失败诊断
1. **检查排布对齐：** 各参数张量排布后最外层形状是否一致？
2. **检查 squeeze/expand：** 是否遗漏了 squeeze 导致维度不匹配？
3. **检查累加器精度：** 中间计算是否使用 `ntl.float32`？
4. **检查数值稳定性：** 归约前是否需要减去最大值（如 softmax）？
5. **检查 dtype 访问：** 嵌套张量的 `x.dtype` 可能也是张量，需用 `x.dtype.dtype` 访问内层类型

### 6.2 编译失败诊断
1. **检查 Symbol 声明：** `meta=True` 与 `constexpr=True` 是否混用？
2. **检查元操作链：** tile → expand → squeeze 的顺序和参数是否正确？
3. **检查张量嵌套层级：** 过多层嵌套可能导致编译复杂度爆炸
4. **检查 ninetoothed.make 参数：** tensors 元组的顺序是否与 arrangement/application 参数一致？

### 6.3 性能瓶颈诊断
1. **内存带宽分析：** 检查 tile 是否与连续维度对齐（合并访问）
2. **计算利用率分析：** BLOCK_SIZE 是否过小导致占用率不足？
3. **寄存器压力分析：** application 中临时变量是否过多？
4. **Bank Conflict 分析：** 多维 tile 是否需要 permute 来避免冲突？

## 7. 支持的平台与限制

### 7.1 支持平台
- NVIDIA GPU（CUDA 生态）
- 沐曦 MACA 平台（CUDA 兼容生态）

### 7.2 不支持平台
- 昇腾（Ascend）等异构平台
- 未标准化的极端低比特（如 FP4）对齐约束

### 7.3 算子场景限制
- 暂不覆盖完全动态 Shape 且控制流高度复杂的算子生成
- 避免触发编译超时的场景（过多层嵌套张量）

## 8. 自测任务设计

### 8.1 逐元素/广播算子
**任务：** 使用 arrange-and-apply 范式编写带特定 dtype 与 broadcast 约束的 `SiLU`
**验证点：**
- arrangement 中 tile + expand 正确处理广播
- application 中使用 `ntl` 原语实现激活函数
- 边界条件处理

### 8.2 归约/分块算子
**任务：** 编写 `Softmax`，重点测试二次 tile + 迭代归约
**验证点：**
- arrangement 中沿归约维度的二次 tile 展开
- application 中数值稳定性处理（减去最大值）
- `ntl.sum`、`ntl.exp` 的正确使用

### 8.3 布局敏感算子
**任务：** 引入特定 stride，考察 `offsets` 和 `stride` 原语的正确使用
**验证点：**
- 使用 `x.offsets()` 和 `x.source.stride(dim)` 处理非连续访问
- 访存合并优化
- 尽量不使用底层原语以保持抽象

### 8.4 性能诊断与优化
**任务：** 给定含冗余操作的历史代码，要求智能体通过分析 arrangement 和 application 定位瓶颈
**验证点：**
- 排布是否合理（最外层形状一致、无冗余维度）
- 是否正确使用 `meta=True` 自动调优
- 最小修复原则

## 9. 预期量化指标

1. **正确性指标：** correctness 测试通过率 100%（满足对应数据类型容差）
2. **性能指标：** 算子计算带宽或吞吐量达到参考基线的 90% 以上
3. **代码质量指标：** 补丁具有最小性，无无关重构或破坏性改动
4. **效率指标：** 平均开发时间相比传统方法减少 50% 以上

## 10. 资源文件说明

### 10.1 参考资料 (`references/`)
- `nine_toothed_dsl_spec.md` — NineToothed DSL 完整开发规范
- `cuda_memory_optimization_guide.md` — CUDA/MACA 内存层级优化指南

### 10.2 自动化脚本 (`scripts/`)
- `run_correctness.py` — 自动化精度比对
- `run_benchmark.sh` — 基线拉取、编译与性能统计

### 10.3 示例代码 (`examples/`)
- `softmax_example/` — 完整的 Softmax 算子开发与优化闭环

## 11. 版本信息

- **版本：** 1.1.0
- **创建日期：** 2026-05-20
- **最后更新：** 2026-05-20
- **兼容框架：** NineToothed（基于 Triton）
- **支持平台：** NVIDIA GPU, 沐曦 MACA