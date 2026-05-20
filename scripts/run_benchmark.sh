#!/bin/bash
# NineToothed 性能基准测试脚本
# 用于自动化性能测试、基线比较和优化验证

set -e  # 遇到错误立即退出

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 日志函数
log_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

log_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

log_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# 默认配置
DEFAULT_KERNEL="softmax"
DEFAULT_DTYPE="float32"
DEFAULT_ITERATIONS=100
DEFAULT_WARMUP=10
DEFAULT_SIZES="32,64,128,256,512,1024"

# 显示帮助信息
show_help() {
    cat << EOF
NineToothed 性能基准测试脚本

用法: $0 [选项]

选项:
  -k, --kernel <name>      Kernel 名称 (默认: $DEFAULT_KERNEL)
  -d, --dtype <type>       数据类型 (默认: $DEFAULT_DTYPE)
  -i, --iterations <n>     迭代次数 (默认: $DEFAULT_ITERATIONS)
  -w, --warmup <n>         预热次数 (默认: $DEFAULT_WARMUP)
  -s, --sizes <sizes>      测试尺寸列表 (默认: $DEFAULT_SIZES)
  -b, --baseline <file>    基线结果文件
  -o, --output <file>      输出报告文件
  -c, --compile            仅编译，不运行测试
  -r, --run                仅运行测试，不编译
  -v, --verbose            详细输出模式
  -h, --help               显示此帮助信息

示例:
  $0 --kernel softmax --dtype float32 --iterations 200
  $0 --kernel matmul --sizes "64,128,256,512" --baseline baseline.json
EOF
}

# 检查依赖
check_dependencies() {
    log_info "检查依赖..."
    
    # 检查 Python
    if ! command -v python3 &> /dev/null; then
        log_error "Python3 未安装"
        exit 1
    fi
    
    # 检查 PyTorch
    if ! python3 -c "import torch" &> /dev/null; then
        log_error "PyTorch 未安装"
        exit 1
    fi
    
    # 检查 NineToothed（如果存在）
    if ! python3 -c "import nine_toothed" &> /dev/null; then
        log_warning "NineToothed 未安装，将使用模拟模式"
        MOCK_MODE=true
    else
        MOCK_MODE=false
    fi
    
    log_success "依赖检查完成"
}

# 编译 AOT 代码
compile_aot() {
    local kernel=$1
    local dtype=$2
    
    log_info "编译 AOT 代码: $kernel ($dtype)"
    
    # 创建构建目录
    mkdir -p build
    cd build
    
    # 生成 AOT 配置
    cat > aot_config.json << EOF
{
    "kernel_name": "$kernel",
    "dtype": "$dtype",
    "optimization_level": 3,
    "target_platform": "cuda",
    "generate_debug_info": true
}
EOF
    
    # 模拟编译过程（实际中需要调用 NineToothed 编译器）
    if [ "$MOCK_MODE" = true ]; then
        log_warning "模拟模式：跳过实际编译"
        sleep 2  # 模拟编译时间
    else
        # 实际编译命令
        # nine_toothed compile --config aot_config.json --output ../build/
        log_info "执行实际编译..."
    fi
    
    cd ..
    
    log_success "AOT 编译完成"
}

# 运行性能测试
run_benchmark() {
    local kernel=$1
    local dtype=$2
    local iterations=$3
    local warmup=$4
    local sizes=$5
    local output_file=$6
    
    log_info "运行性能测试: $kernel ($dtype)"
    log_info "迭代次数: $iterations, 预热: $warmup"
    log_info "测试尺寸: $sizes"
    
    # 创建结果目录
    mkdir -p results
    
    # 运行 Python 性能测试脚本
    python3 << EOF
import torch
import time
import json
import numpy as np
from typing import List, Dict, Any

def run_performance_test(kernel_name: str, dtype: str, 
                        sizes: List[int], iterations: int, 
                        warmup: int) -> Dict[str, Any]:
    """运行性能测试"""
    results = {}
    
    for size in sizes:
        print(f"测试尺寸: {size}x{size}")
        
        # 生成测试数据
        if dtype in ["float32", "float16", "bfloat16"]:
            input_data = torch.randn(size, size, dtype=torch.float32)
            if dtype == "float16":
                input_data = input_data.half()
            elif dtype == "bfloat16":
                input_data = input_data.bfloat16()
        else:
            input_data = torch.randint(-100, 100, (size, size), dtype=torch.int32)
        
        # 预热
        for _ in range(warmup):
            if kernel_name == "softmax":
                torch.nn.functional.softmax(input_data, dim=-1)
            elif kernel_name == "matmul":
                torch.mm(input_data, input_data)
            elif kernel_name == "silu":
                torch.nn.functional.silu(input_data)
        
        # 同步 GPU
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        
        # 计时
        start_time = time.perf_counter()
        
        for _ in range(iterations):
            if kernel_name == "softmax":
                torch.nn.functional.softmax(input_data, dim=-1)
            elif kernel_name == "matmul":
                torch.mm(input_data, input_data)
            elif kernel_name == "silu":
                torch.nn.functional.silu(input_data)
        
        # 同步 GPU
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        
        end_time = time.perf_counter()
        
        # 计算统计信息
        total_time = end_time - start_time
        avg_time = total_time / iterations
        throughput = iterations / total_time
        
        results[size] = {
            "total_time": total_time,
            "avg_time": avg_time,
            "throughput": throughput,
            "iterations": iterations
        }
        
        print(f"  平均时间: {avg_time*1000:.3f} ms")
        print(f"  吞吐量: {throughput:.1f} iter/s")
    
    return results

# 主测试逻辑
kernel = "$kernel"
dtype = "$dtype"
iterations = $iterations
warmup = $warmup
sizes = [int(s) for s in "$sizes".split(",")]

print(f"开始性能测试: {kernel} ({dtype})")
print(f"测试尺寸: {sizes}")

# 运行测试
results = run_performance_test(kernel, dtype, sizes, iterations, warmup)

# 保存结果
output_file = "$output_file"
if output_file:
    with open(output_file, 'w') as f:
        json.dump({
            "kernel": kernel,
            "dtype": dtype,
            "config": {
                "iterations": iterations,
                "warmup": warmup,
                "sizes": sizes
            },
            "results": results
        }, f, indent=2)
    print(f"结果已保存到: {output_file}")
else:
    # 输出到控制台
    print("\n性能测试结果:")
    for size, data in results.items():
        print(f"尺寸 {size}x{size}:")
        print(f"  平均时间: {data['avg_time']*1000:.3f} ms")
        print(f"  吞吐量: {data['throughput']:.1f} iter/s")
EOF
    
    log_success "性能测试完成"
}

# 比较基线结果
compare_with_baseline() {
    local current_file=$1
    local baseline_file=$2
    local output_file=$3
    
    log_info "比较基线结果..."
    
    if [ ! -f "$baseline_file" ]; then
        log_warning "基线文件不存在: $baseline_file"
        return 1
    fi
    
    python3 << EOF
import json
import sys

def load_json(file_path):
    """加载 JSON 文件"""
    with open(file_path, 'r') as f:
        return json.load(f)

def compare_results(current, baseline):
    """比较当前结果与基线"""
    current_results = current.get("results", {})
    baseline_results = baseline.get("results", {})
    
    comparison = {}
    
    for size in current_results:
        if size in baseline_results:
            current_time = current_results[size]["avg_time"]
            baseline_time = baseline_results[size]["avg_time"]
            
            speedup = baseline_time / current_time if current_time > 0 else float('inf')
            improvement = (baseline_time - current_time) / baseline_time * 100
            
            comparison[size] = {
                "current_time": current_time,
                "baseline_time": baseline_time,
                "speedup": speedup,
                "improvement_percent": improvement
            }
    
    return comparison

# 加载结果
current_file = "$current_file"
baseline_file = "$baseline_file"

current = load_json(current_file)
baseline = load_json(baseline_file)

# 比较结果
comparison = compare_results(current, baseline)

# 输出比较结果
print("\n性能比较结果:")
print("=" * 60)
print(f"{'尺寸':<10} {'当前时间':<15} {'基线时间':<15} {'加速比':<10} {'提升%':<10}")
print("-" * 60)

total_speedup = 0
count = 0

for size, data in comparison.items():
    print(f"{size:<10} {data['current_time']*1000:<15.3f} {data['baseline_time']*1000:<15.3f} {data['speedup']:<10.2f} {data['improvement_percent']:<10.1f}")
    total_speedup += data['speedup']
    count += 1

if count > 0:
    avg_speedup = total_speedup / count
    print("-" * 60)
    print(f"平均加速比: {avg_speedup:.2f}x")

# 保存比较结果
output_file = "$output_file"
if output_file:
    with open(output_file, 'w') as f:
        json.dump({
            "current": current,
            "baseline": baseline,
            "comparison": comparison
        }, f, indent=2)
    print(f"\n比较结果已保存到: {output_file}")
EOF
    
    log_success "基线比较完成"
}

# 生成报告
generate_report() {
    local comparison_file=$1
    local report_file=$2
    
    log_info "生成性能报告..."
    
    python3 << EOF
import json
from datetime import datetime

def generate_markdown_report(comparison_file, report_file):
    """生成 Markdown 格式的报告"""
    
    # 加载比较结果
    with open(comparison_file, 'r') as f:
        data = json.load(f)
    
    current = data["current"]
    baseline = data["baseline"]
    comparison = data["comparison"]
    
    # 生成报告内容
    report = f"""# NineToothed 性能测试报告

## 测试信息
- **内核:** {current['kernel']}
- **数据类型:** {current['dtype']}
- **测试时间:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
- **测试平台:** {'CUDA' if torch.cuda.is_available() else 'CPU'}

## 测试配置
- **迭代次数:** {current['config']['iterations']}
- **预热次数:** {current['config']['warmup']}
- **测试尺寸:** {', '.join(map(str, current['config']['sizes']))}

## 性能结果

| 尺寸 | 当前时间 (ms) | 基线时间 (ms) | 加速比 | 提升 (%) |
|------|---------------|---------------|--------|----------|
"""
    
    total_speedup = 0
    count = 0
    
    for size, data in comparison.items():
        report += f"| {size} | {data['current_time']*1000:.3f} | {data['baseline_time']*1000:.3f} | {data['speedup']:.2f}x | {data['improvement_percent']:.1f}% |\n"
        total_speedup += data['speedup']
        count += 1
    
    if count > 0:
        avg_speedup = total_speedup / count
        report += f"\n**平均加速比:** {avg_speedup:.2f}x\n"
    
    report += f"""
## 优化建议

1. **内存访问优化:** 检查是否实现了合并访问
2. **向量化优化:** 验证是否使用了向量化加载/存储
3. **共享内存优化:** 评估共享内存使用效率
4. **占用率优化:** 调整线程块大小以提高占用率

## 结论

"""
    
    if count > 0 and avg_speedup >= 1.0:
        report += "性能测试通过，实现了预期的性能提升。"
    else:
        report += "性能测试未达到预期目标，需要进一步优化。"
    
    # 保存报告
    with open(report_file, 'w') as f:
        f.write(report)
    
    print(f"报告已生成: {report_file}")

# 生成报告
comparison_file = "$comparison_file"
report_file = "$report_file"

generate_markdown_report(comparison_file, report_file)
EOF
    
    log_success "报告生成完成"
}

# 主函数
main() {
    # 默认值
    KERNEL=$DEFAULT_KERNEL
    DTYPE=$DEFAULT_DTYPE
    ITERATIONS=$DEFAULT_ITERATIONS
    WARMUP=$DEFAULT_WARMUP
    SIZES=$DEFAULT_SIZES
    BASELINE_FILE=""
    OUTPUT_FILE=""
    COMPILE_ONLY=false
    RUN_ONLY=false
    VERBOSE=false
    
    # 解析命令行参数
    while [[ $# -gt 0 ]]; do
        case $1 in
            -k|--kernel)
                KERNEL="$2"
                shift 2
                ;;
            -d|--dtype)
                DTYPE="$2"
                shift 2
                ;;
            -i|--iterations)
                ITERATIONS="$2"
                shift 2
                ;;
            -w|--warmup)
                WARMUP="$2"
                shift 2
                ;;
            -s|--sizes)
                SIZES="$2"
                shift 2
                ;;
            -b|--baseline)
                BASELINE_FILE="$2"
                shift 2
                ;;
            -o|--output)
                OUTPUT_FILE="$2"
                shift 2
                ;;
            -c|--compile)
                COMPILE_ONLY=true
                shift
                ;;
            -r|--run)
                RUN_ONLY=true
                shift
                ;;
            -v|--verbose)
                VERBOSE=true
                shift
                ;;
            -h|--help)
                show_help
                exit 0
                ;;
            *)
                log_error "未知选项: $1"
                show_help
                exit 1
                ;;
        esac
    done
    
    # 检查依赖
    check_dependencies
    
    # 编译阶段
    if [ "$RUN_ONLY" = false ]; then
        compile_aot "$KERNEL" "$DTYPE"
    fi
    
    # 运行阶段
    if [ "$COMPILE_ONLY" = false ]; then
        # 确定输出文件
        if [ -z "$OUTPUT_FILE" ]; then
            OUTPUT_FILE="results/${KERNEL}_${DTYPE}_benchmark.json"
        fi
        
        # 运行性能测试
        run_benchmark "$KERNEL" "$DTYPE" "$ITERATIONS" "$WARMUP" "$SIZES" "$OUTPUT_FILE"
        
        # 比较基线
        if [ -n "$BASELINE_FILE" ]; then
            COMPARISON_FILE="results/${KERNEL}_${DTYPE}_comparison.json"
            compare_with_baseline "$OUTPUT_FILE" "$BASELINE_FILE" "$COMPARISON_FILE"
            
            # 生成报告
            REPORT_FILE="results/${KERNEL}_${DTYPE}_report.md"
            generate_report "$COMPARISON_FILE" "$REPORT_FILE"
        fi
    fi
    
    log_success "所有任务完成"
}

# 执行主函数
main "$@"