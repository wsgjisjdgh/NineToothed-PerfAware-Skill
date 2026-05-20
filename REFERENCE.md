# REFERENCE

## 参考资料与引用

### 1. 核心参考

| 来源 | 用途 | 链接 |
|------|------|------|
| PasteTriton Operator Skill Specification | 六阶段工作流设计、优化策略评估框架、终止条件设计 | 赛题组提供 |
| NineToothed 官方文档 | DSL 核心概念（Symbol/Tensor/arrange-and-apply）、原语参考 | 赛题组提供 |
| Triton 官方文档 | 底层 GPU 编程原语参考 | https://triton-lang.org |

### 2. 学术参考

| 论文/资源 | 用途 |
|-----------|------|
| Online Normalizer Calculation for Softmax (Milakov & Gimelshein, 2018) | Softmax 数值稳定性设计 |
| Roofline Model (Williams et al., 2009) | 计算访存比分析方法 |
| CUDA C++ Programming Guide | 内存层级与合并访问优化 |

### 3. 开源项目参考

| 项目 | 用途 |
|------|------|
| PyTorch | 参考实现基准 |
| Triton | 底层内核编程模型 |
| Triton tutorials | 分块矩阵乘法等算法参考 |

### 4. 工具依赖

| 工具 | 版本 | 用途 |
|------|------|------|
| Python | 3.8+ | 脚本运行 |
| PyTorch | 2.0+ | 参考实现与精度验证 |
| NineToothed | 最新 | 算子开发框架 |
| NumPy | 1.24+ | 辅助数值计算 |

### 5. 设计灵感

- **防死循环机制：** 受软件工程中"熔断器"（Circuit Breaker）模式启发
- **六阶段工作流：** 参考 PasteTriton 的阶段隔离设计，适配 NineToothed 的 arrange-and-apply 范式
- **精度容差标准：** 参考 PyTorch 的 `torch.allclose` 默认容差和行业实践