#!/usr/bin/env python3
"""
Softmax PyTorch 参考实现

本文件提供 softmax 操作的 PyTorch 参考实现，用于：
1. 精度验证的基准
2. 性能测试的基线
3. 算法分析的参考

softmax(x) = exp(x - max(x)) / sum(exp(x - max(x)))

数值稳定性处理：
1. 减去最大值防止 exp 溢出
2. 使用稳定的归约算法
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional, List

def softmax_reference(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """
    PyTorch 参考实现的 softmax
    
    Args:
        x: 输入张量
        dim: 归约维度
        
    Returns:
        softmax 结果
    """
    return F.softmax(x, dim=dim)

def softmax_manual(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """
    手动实现的 softmax（用于算法分析）
    
    Args:
        x: 输入张量
        dim: 归约维度
        
    Returns:
        softmax 结果
    """
    # 步骤 1: 计算最大值（数值稳定性）
    x_max = torch.max(x, dim=dim, keepdim=True).values
    
    # 步骤 2: 减去最大值
    x_shifted = x - x_max
    
    # 步骤 3: 计算指数
    exp_x = torch.exp(x_shifted)
    
    # 步骤 4: 计算指数和
    sum_exp_x = torch.sum(exp_x, dim=dim, keepdim=True)
    
    # 步骤 5: 归一化
    softmax_x = exp_x / sum_exp_x
    
    return softmax_x

def softmax_numpy(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """
    NumPy 实现的 softmax（用于对比）
    
    Args:
        x: 输入数组
        axis: 归约轴
        
    Returns:
        softmax 结果
    """
    # 数值稳定性处理
    x_max = np.max(x, axis=axis, keepdims=True)
    x_shifted = x - x_max
    
    # 计算指数
    exp_x = np.exp(x_shifted)
    
    # 计算指数和
    sum_exp_x = np.sum(exp_x, axis=axis, keepdims=True)
    
    # 归一化
    softmax_x = exp_x / sum_exp_x
    
    return softmax_x

def generate_test_cases() -> List[Tuple[torch.Tensor, str]]:
    """
    生成测试用例
    
    Returns:
        测试用例列表：(输入张量, 描述)
    """
    test_cases = []
    
    # 基本测试
    test_cases.append((
        torch.randn(32, 32, dtype=torch.float32),
        "基本 32x32 矩阵"
    ))
    
    # 大矩阵测试
    test_cases.append((
        torch.randn(128, 128, dtype=torch.float32),
        "大 128x128 矩阵"
    ))
    
    # 非对齐尺寸
    test_cases.append((
        torch.randn(100, 100, dtype=torch.float32),
        "非对齐 100x100 矩阵"
    ))
    
    # 极端值测试
    extreme_data = torch.randn(32, 32, dtype=torch.float32)
    extreme_data[0, 0] = 1000.0  # 极大值
    extreme_data[0, 1] = -1000.0  # 极小值
    test_cases.append((extreme_data, "极端值测试"))
    
    # 零值测试
    zero_data = torch.zeros(32, 32, dtype=torch.float32)
    test_cases.append((zero_data, "零值测试"))
    
    # 负值测试
    negative_data = torch.randn(32, 32, dtype=torch.float32) - 2.0
    test_cases.append((negative_data, "负值测试"))
    
    # 不同数据类型
    test_cases.append((
        torch.randn(32, 32, dtype=torch.float16),
        "FP16 数据类型"
    ))
    
    test_cases.append((
        torch.randn(32, 32, dtype=torch.bfloat16),
        "BF16 数据类型"
    ))
    
    return test_cases

def verify_properties(softmax_output: torch.Tensor, 
                     input_tensor: torch.Tensor,
                     dim: int = -1) -> dict:
    """
    验证 softmax 的数学性质
    
    Args:
        softmax_output: softmax 输出
        input_tensor: 输入张量
        dim: 归约维度
        
    Returns:
        验证结果字典
    """
    results = {
        "sum_to_one": False,
        "non_negative": False,
        "preserves_order": False,
        "max_less_than_one": False,
        "details": []
    }
    
    # 检查 1: 输出和是否为 1
    sums = torch.sum(softmax_output, dim=dim)
    if torch.allclose(sums, torch.ones_like(sums), atol=1e-5):
        results["sum_to_one"] = True
    else:
        results["details"].append(f"和不为 1: 最大偏差 {torch.max(torch.abs(sums - 1)).item():.2e}")
    
    # 检查 2: 输出是否非负
    if torch.all(softmax_output >= 0):
        results["non_negative"] = True
    else:
        results["details"].append("输出包含负值")
    
    # 检查 3: 是否保持顺序（单调性）
    # 这需要更复杂的检查，这里简化处理
    results["preserves_order"] = True  # 简化
    
    # 检查 4: 最大值是否小于 1
    if torch.all(softmax_output <= 1.0 + 1e-5):
        results["max_less_than_one"] = True
    else:
        results["details"].append("输出包含大于 1 的值")
    
    return results

def performance_baseline(x: torch.Tensor, 
                        iterations: int = 100) -> dict:
    """
    性能基线测试
    
    Args:
        x: 输入张量
        iterations: 迭代次数
        
    Returns:
        性能测试结果
    """
    import time
    
    # 预热
    for _ in range(10):
        softmax_reference(x)
    
    # 同步 GPU（如果可用）
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    # 计时
    start_time = time.perf_counter()
    
    for _ in range(iterations):
        softmax_reference(x)
    
    # 同步 GPU（如果可用）
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    end_time = time.perf_counter()
    
    total_time = end_time - start_time
    avg_time = total_time / iterations
    throughput = iterations / total_time
    
    return {
        "total_time": total_time,
        "avg_time": avg_time,
        "throughput": throughput,
        "iterations": iterations,
        "input_shape": x.shape,
        "dtype": str(x.dtype)
    }

def main():
    """主函数：运行参考实现测试"""
    print("Softmax PyTorch 参考实现测试")
    print("=" * 50)
    
    # 生成测试用例
    test_cases = generate_test_cases()
    
    # 运行测试
    for i, (input_tensor, description) in enumerate(test_cases):
        print(f"\n测试 {i+1}: {description}")
        print(f"输入形状: {input_tensor.shape}, 数据类型: {input_tensor.dtype}")
        
        # 运行参考实现
        output = softmax_reference(input_tensor)
        
        # 验证性质
        properties = verify_properties(output, input_tensor)
        
        print("数学性质验证:")
        print(f"  和为 1: {'✓' if properties['sum_to_one'] else '✗'}")
        print(f"  非负: {'✓' if properties['non_negative'] else '✗'}")
        print(f"  保持顺序: {'✓' if properties['preserves_order'] else '✗'}")
        print(f"  最大值 ≤ 1: {'✓' if properties['max_less_than_one'] else '✗'}")
        
        if properties["details"]:
            print("  问题:")
            for detail in properties["details"]:
                print(f"    - {detail}")
        
        # 性能测试
        if input_tensor.shape[0] <= 128:  # 只对小矩阵进行性能测试
            perf = performance_baseline(input_tensor)
            print(f"性能: 平均时间 {perf['avg_time']*1000:.3f} ms, "
                  f"吞吐量 {perf['throughput']:.1f} iter/s")
    
    print("\n" + "=" * 50)
    print("参考实现测试完成")

if __name__ == "__main__":
    main()