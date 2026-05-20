# Softmax 算子开发示例

本示例展示了如何使用 NineToothed-PerfAware-Skill 开发一个高性能的 Softmax 算子。

## 目录结构

```
softmax_example/
├── README.md                 # 本文件
├── reference_implementation.py  # PyTorch 参考实现
├── ninetoothed_implementation.py # NineToothed 实现
├── performance_test.py       # 性能测试脚本
├── optimization_log.md       # 优化记录
└── results/                  # 测试结果
    ├── correctness_report.md # 精度验证报告
    └── performance_report.md # 性能测试报告
```

## 算子特征分析

### 1. 算子类型
- **类型:** 归约/分块算子
- **特点:** 需要跨行归约，计算 softmax(x) = exp(x) / sum(exp(x))

### 2. 内存访问模式
- **输入访问:** 连续访问（行优先）
- **输出访问:** 连续访问（行优先）
- **中间结果:** 需要临时存储 exp(x) 和 sum(exp(x))

### 3. 性能瓶颈预判
- **内存受限:** 由于需要多次读写数据
- **数值稳定性:** 需要处理 exp 溢出问题
- **归约效率:** 需要高效的行归约实现

## 开发流程

### 阶段 1: 算法分析
1. 分析 PyTorch 参考实现
2. 识别计算流程和内存访问模式
3. 确定性能优化方向

### 阶段 2: 初始 Kernel 编写
1. 实现基本的 softmax 逻辑
2. 处理边界条件和数值稳定性
3. 验证正确性

### 阶段 3: 参数空间定义
1. 定义分块大小搜索空间
2. 配置向量化对齐参数
3. 设置并发参数范围

### 阶段 4: 精度验证闭环
1. 运行精度验证脚本
2. 检查边界情况
3. 确保数值稳定性

### 阶段 5: 性能迭代优化
1. 评估内存合并访问
2. 优化向量化加载
3. 减少共享内存冲突
4. 调整软件流水线

### 阶段 6: 输出标准报告
1. 生成最终代码
2. 输出性能对比结果
3. 记录优化策略

## 运行示例

### 1. 精度验证
```bash
python run_correctness.py --kernel softmax --dtype float32
```

### 2. 性能测试
```bash
bash run_benchmark.sh --kernel softmax --dtype float32 --iterations 200
```

### 3. 生成报告
```bash
python generate_report.py --kernel softmax --comparison results/softmax_comparison.json
```

## 预期结果

### 精度验证
- 所有测试用例通过容差检查
- 无 NaN 或 Inf 输出
- 边界情况处理正确

### 性能指标
- 达到参考基线 90% 以上的性能
- 内存带宽利用率 > 80%
- 计算效率 > 70%

## 优化记录

详细的优化过程记录在 `optimization_log.md` 中。

## 注意事项

1. **数值稳定性:** 必须处理 exp 溢出问题
2. **内存访问:** 确保合并访问模式
3. **边界条件:** 正确处理非对齐尺寸
4. **性能分析:** 使用性能分析工具识别瓶颈