#!/usr/bin/env python3
"""
NineToothed 算子精度验证脚本

本脚本用于自动化验证 NineToothed 算子与 PyTorch 参考实现的精度对齐。
支持多种数据类型和容差标准。

使用方法:
    python run_correctness.py --kernel <kernel_name> --dtype <dtype> [--tolerance <tolerance>]
"""

import argparse
import sys
import os
import numpy as np
import torch
from typing import Tuple, Dict, Any, Optional

# 添加项目路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

class ToleranceConfig:
    """容差配置类"""
    
    def __init__(self, dtype: str):
        self.dtype = dtype
        self.set_tolerances()
    
    def set_tolerances(self):
        """根据数据类型设置容差"""
        if self.dtype == "float32":
            self.rtol = 1e-5
            self.atol = 1e-5
        elif self.dtype == "float16":
            self.rtol = 1e-3
            self.atol = 1e-3
        elif self.dtype == "bfloat16":
            self.rtol = 1e-2
            self.atol = 1e-2
        elif self.dtype in ["int32", "int64"]:
            self.rtol = 0
            self.atol = 0
        else:
            raise ValueError(f"不支持的数据类型: {self.dtype}")
    
    def __str__(self):
        return f"Tolerance(dtype={self.dtype}, rtol={self.rtol}, atol={self.atol})"

class CorrectnessChecker:
    """精度检查器"""
    
    def __init__(self, tolerance_config: ToleranceConfig):
        self.tolerance = tolerance_config
    
    def check_elementwise(self, reference: torch.Tensor, 
                         test: torch.Tensor) -> Dict[str, Any]:
        """检查逐元素精度"""
        result = {
            "passed": True,
            "max_absolute_error": 0.0,
            "max_relative_error": 0.0,
            "has_nan": False,
            "has_inf": False,
            "details": []
        }
        
        # 检查 NaN
        if torch.isnan(test).any():
            result["has_nan"] = True
            result["passed"] = False
            result["details"].append("输出包含 NaN")
        
        # 检查 Inf
        if torch.isinf(test).any():
            result["has_inf"] = True
            result["passed"] = False
            result["details"].append("输出包含 Inf")
        
        if not result["passed"]:
            return result
        
        # 计算误差
        abs_error = torch.abs(reference - test)
        rel_error = abs_error / (torch.abs(reference) + 1e-8)
        
        result["max_absolute_error"] = abs_error.max().item()
        result["max_relative_error"] = rel_error.max().item()
        
        # 检查容差
        if self.tolerance.dtype in ["int32", "int64"]:
            # 整数类型必须精确匹配
            if not torch.equal(reference, test):
                result["passed"] = False
                result["details"].append("整数类型必须精确匹配")
        else:
            # 浮点类型检查容差
            if not torch.allclose(reference, test, 
                                 rtol=self.tolerance.rtol, 
                                 atol=self.tolerance.atol):
                result["passed"] = False
                result["details"].append(
                    f"超出容差范围: rtol={self.tolerance.rtol}, atol={self.tolerance.atol}"
                )
        
        return result
    
    def check_boundary_cases(self, test_func, 
                            boundary_cases: list) -> Dict[str, Any]:
        """检查边界情况"""
        results = []
        
        for case_name, input_data in boundary_cases:
            try:
                # 运行测试函数
                output = test_func(input_data)
                
                # 检查输出
                if torch.isnan(output).any():
                    results.append((case_name, False, "输出包含 NaN"))
                elif torch.isinf(output).any():
                    results.append((case_name, False, "输出包含 Inf"))
                else:
                    results.append((case_name, True, "通过"))
            except Exception as e:
                results.append((case_name, False, f"异常: {str(e)}"))
        
        # 检查是否所有边界情况都通过
        all_passed = all(passed for _, passed, _ in results)
        
        return {
            "all_passed": all_passed,
            "results": results
        }

def generate_test_data(shape: Tuple[int, ...], dtype: str) -> torch.Tensor:
    """生成测试数据"""
    if dtype in ["float32", "float16", "bfloat16"]:
        # 生成浮点数据
        data = torch.randn(shape, dtype=torch.float32)
        if dtype == "float16":
            data = data.half()
        elif dtype == "bfloat16":
            data = data.bfloat16()
        return data
    elif dtype in ["int32", "int64"]:
        # 生成整数数据
        data = torch.randint(-100, 100, shape, dtype=torch.int32)
        if dtype == "int64":
            data = data.long()
        return data
    else:
        raise ValueError(f"不支持的数据类型: {dtype}")

def run_correctness_test(kernel_name: str, dtype: str, 
                        custom_tolerance: Optional[float] = None) -> bool:
    """运行精度测试"""
    print(f"开始精度测试: {kernel_name}, 数据类型: {dtype}")
    
    # 设置容差
    tolerance_config = ToleranceConfig(dtype)
    if custom_tolerance is not None:
        tolerance_config.rtol = custom_tolerance
        tolerance_config.atol = custom_tolerance
    
    print(f"容差配置: {tolerance_config}")
    
    # 创建检查器
    checker = CorrectnessChecker(tolerance_config)
    
    # 这里需要根据具体的 kernel 实现来编写测试逻辑
    # 以下是一个示例框架
    
    try:
        # 1. 生成测试数据
        test_shapes = [
            (32, 32),      # 小矩阵
            (128, 128),    # 中等矩阵
            (1024, 1024),  # 大矩阵
            (1023, 1023),  # 非对齐矩阵
        ]
        
        all_passed = True
        
        for shape in test_shapes:
            print(f"测试形状: {shape}")
            
            # 生成输入数据
            input_data = generate_test_data(shape, dtype)
            
            # 运行参考实现（PyTorch）
            reference_output = run_reference_kernel(input_data)
            
            # 运行 NineToothed 实现
            test_output = run_ninetoohthed_kernel(input_data)
            
            # 检查精度
            result = checker.check_elementwise(reference_output, test_output)
            
            if not result["passed"]:
                print(f"  失败: {result['details']}")
                all_passed = False
            else:
                print(f"  通过: 最大绝对误差={result['max_absolute_error']:.2e}, "
                      f"最大相对误差={result['max_relative_error']:.2e}")
        
        # 2. 检查边界情况
        boundary_cases = [
            ("极小矩阵", generate_test_data((1, 1), dtype)),
            ("大跨步矩阵", generate_test_data((100, 1), dtype)),
            ("非对齐尺寸", generate_test_data((100, 100), dtype)),
        ]
        
        boundary_result = checker.check_boundary_cases(
            run_ninetoohthed_kernel, boundary_cases
        )
        
        if not boundary_result["all_passed"]:
            print("边界情况测试失败:")
            for case_name, passed, message in boundary_result["results"]:
                if not passed:
                    print(f"  {case_name}: {message}")
            all_passed = False
        
        return all_passed
        
    except Exception as e:
        print(f"测试过程中发生异常: {str(e)}")
        return False

def run_reference_kernel(input_data: torch.Tensor) -> torch.Tensor:
    """运行参考实现（需要根据具体 kernel 实现）"""
    # 这里应该调用 PyTorch 的参考实现
    # 示例：对于 SiLU 激活函数
    return torch.nn.functional.silu(input_data)

def run_ninetoohthed_kernel(input_data: torch.Tensor) -> torch.Tensor:
    """运行 NineToothed 实现（需要根据具体 kernel 实现）"""
    # 这里应该调用 NineToothed 的实现
    # 示例：需要替换为实际的 NineToothed kernel 调用
    raise NotImplementedError("需要实现 NineToothed kernel 调用")

def main():
    parser = argparse.ArgumentParser(description="NineToothed 算子精度验证")
    parser.add_argument("--kernel", type=str, required=True,
                       help="Kernel 名称")
    parser.add_argument("--dtype", type=str, default="float32",
                       choices=["float32", "float16", "bfloat16", "int32", "int64"],
                       help="数据类型")
    parser.add_argument("--tolerance", type=float, default=None,
                       help="自定义容差（覆盖默认值）")
    
    args = parser.parse_args()
    
    # 运行测试
    passed = run_correctness_test(args.kernel, args.dtype, args.tolerance)
    
    # 输出结果
    if passed:
        print("✓ 精度测试通过")
        sys.exit(0)
    else:
        print("✗ 精度测试失败")
        sys.exit(1)

if __name__ == "__main__":
    main()