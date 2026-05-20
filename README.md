# NineToothed 性能感知算子开发助手 (NineToothed-PerfAware-Skill)

## 项目简介

NineToothed-PerfAware-Skill 是一个专门为 AI 智能体设计的性能感知算子开发助手，旨在指导 AI 智能体在 NineToothed 框架下开发高性能 GPU 算子。

## 核心特性

### 1. 严格的六阶段工作流
- **阶段 1:** 算法分析与特征提取
- **阶段 2:** 初始 Kernel 编写
- **阶段 3:** 参数空间定义
- **阶段 4:** 精度验证闭环
- **阶段 5:** 性能迭代优化
- **阶段 6:** 输出标准报告

### 2. 性能优化策略
- 内存合并访问优化
- 向量化加载与存储
- 共享内存银行冲突避免
- 软件流水线与异步访存优化
- 寄存器压力调节
- 指令级并行与內联数学函数

### 3. 防死循环机制
- 精度失败熔断：连续 3 次精度验证未通过
- 性能优化饱和：连续 3 次性能提升 < 3%
- 最大迭代限制：硬性限制 12 次
- AOT 编译失败：连续 2 次编译失败

### 4. 多平台支持
- NVIDIA GPU (CUDA 生态)
- 沐曦 MACA 平台 (CUDA 兼容生态)

## 项目结构

```
NineToothed-PerfAware-Skill/
├── SKILL.md                    # 主要的 skill 规范文档
├── README.md                   # 本文件
├── .gitignore                  # Git 忽略文件
├── references/                 # 参考资料
│   ├── nine_toothed_dsl_spec.md    # NineToothed DSL 开发规范
│   └── cuda_memory_optimization_guide.md  # CUDA 内存优化指南
├── scripts/                    # 自动化脚本
│   ├── run_correctness.py      # 精度验证脚本
│   └── run_benchmark.sh        # 性能测试脚本
└── examples/                   # 示例代码
    └── softmax_example/        # Softmax 算子示例
        ├── README.md           # 示例说明
        ├── reference_implementation.py  # PyTorch 参考实现
        ├── ninetoothed_implementation.py  # NineToothed 实现
        ├── performance_test.py  # 性能测试脚本
        └── optimization_log.md  # 优化记录
```

## 支持的算子类型

### 1. 逐元素/广播类算子
- `add` - 元素加法
- `gelu` - GELU 激活函数
- `silu` - SiLU 激活函数
- `relu` - ReLU 激活函数

### 2. 归约/分块类算子
- `softmax` - Softmax 归一化
- `layer_norm` - 层归一化
- `batch_norm` - 批归一化

### 3. 布局敏感类算子
- 带有非连续输入的算子
- 带有步长（stride）的算子
- 带有偏移量（offset）的算子

## 精度验证标准

### 数据类型容差
| 数据类型 | rtol (相对容差) | atol (绝对容差) | 说明 |
|----------|----------------|----------------|------|
| float32  | 1e-5           | 1e-5           | 标准单精度 |
| float16  | 1e-3           | 1e-3           | 混合精度常用 |
| bfloat16 | 1e-2           | 1e-2           | 允许动态范围大但精度稍低 |
| int32/int64 | 0            | 0              | 必须 100% 精确匹配 |

### 硬性检查
1. 容差范围内所有元素匹配
2. 输出 Tensor 中绝对不允许出现 NaN（除非输入包含 NaN）
3. 输出 Tensor 中绝对不允许出现 Inf（除非溢出属于预期行为）
4. 必须覆盖边界情况测试

## 性能指标

### 预期目标
1. **正确性指标:** correctness 测试通过率 100%
2. **性能指标:** 算子计算带宽或吞吐量达到参考基线的 90% 以上
3. **代码质量指标:** 补丁具有最小性，无无关重构或破坏性改动
4. **效率指标:** 平均开发时间相比传统方法减少 50% 以上

## 使用指南

### 1. 安装依赖
```bash
# 基础依赖
pip install torch numpy matplotlib

# 可选依赖（用于性能分析）
pip install nvidia-pyindex
pip install nvidia-nsight-compute
```

### 2. 运行精度验证
```bash
# 验证 softmax 算子
python scripts/run_correctness.py --kernel softmax --dtype float32

# 验证其他算子
python scripts/run_correctness.py --kernel silu --dtype float16
```

### 3. 运行性能测试
```bash
# 运行性能基准测试
bash scripts/run_benchmark.sh --kernel softmax --dtype float32 --iterations 200

# 与基线比较
bash scripts/run_benchmark.sh --kernel softmax --baseline baseline.json
```

### 4. 查看示例
```bash
# 查看 softmax 示例
cd examples/softmax_example
python reference_implementation.py
python ninetoothed_implementation.py
```

## 开发指南

### 1. 新增算子支持
1. 在 `references/` 中添加算子规范
2. 在 `examples/` 中添加实现示例
3. 更新 `SKILL.md` 中的算子类型列表

### 2. 优化策略扩展
1. 在 `SKILL.md` 中添加新的优化策略
2. 在示例中验证优化效果
3. 更新性能测试基准

### 3. 平台适配
1. 在 `references/` 中添加平台特定指南
2. 在 `scripts/` 中添加平台检测脚本
3. 更新 `SKILL.md` 中的平台支持列表

## 贡献指南

### 1. 代码贡献
1. Fork 项目
2. 创建特性分支
3. 提交更改
4. 推送到分支
5. 创建 Pull Request

### 2. 文档贡献
1. 改进现有文档
2. 添加新文档
3. 翻译文档

### 3. 问题反馈
1. 使用 GitHub Issues 报告问题
2. 提供详细的复现步骤
3. 附上相关日志和截图

## 许可证

本项目采用 MIT 许可证 - 详见 [LICENSE](LICENSE) 文件

## 致谢

感谢以下项目和社区的启发：
- Triton - OpenAI 的 GPU 编程框架
- PyTorch - 深度学习框架
- CUDA - NVIDIA GPU 编程平台

## 联系方式

- 项目主页: [GitHub Repository](https://github.com/your-username/NineToothed-PerfAware-Skill)
- 问题反馈: [GitHub Issues](https://github.com/your-username/NineToothed-PerfAware-Skill/issues)
- 邮箱: your-email@example.com

## 更新日志

### v1.0.0 (2026-05-20)
- 初始版本发布
- 支持六阶段工作流
- 支持多种算子类型
- 提供完整的示例和文档