# CUDA/MACA 内存层级优化指南

## 1. 内存层级概述

### 1.1 内存类型与特性

| 内存类型 | 大小 | 带宽 | 延迟 | 作用域 | 生命周期 |
|----------|------|------|------|--------|----------|
| 寄存器 (Registers) | 每线程 255 个 | ~TB/s | 1 周期 | 线程 | 线程 |
| 共享内存 (Shared Memory) | 每块 48-164 KB | ~TB/s | 20-30 周期 | 线程块 | 线程块 |
| L1 缓存 | 每 SM 128 KB | ~TB/s | 30-40 周期 | SM | 线程块 |
| L2 缇存 | 每 GPU 6-40 MB | ~TB/s | 200-300 周期 | GPU | 全局 |
| 全局内存 (Global Memory) | 数 GB-数十 GB | 数百 GB-s | 400-600 周期 | 全局 | 全局 |
| 常量内存 (Constant Memory) | 64 KB | 数百 GB/s | 4-8 周期 | 全局 | 全局 |
| 纹理内存 (Texture Memory) | 数 GB | 数百 GB/s | 400-600 周期 | 全局 | 全局 |

### 1.2 内存访问模式

#### 合并访问 (Coalesced Access)
```cuda
// 最优：相邻线程访问相邻地址
int idx = blockIdx.x * blockDim.x + threadIdx.x;
float val = data[idx];  // 合并访问
```

#### 跨步访问 (Strided Access)
```cuda
// 次优：线程访问有固定步长
int idx = (blockIdx.x * blockDim.x + threadIdx.x) * stride;
float val = data[idx];  // 非合并访问
```

#### 随机访问 (Random Access)
```cuda
// 最差：线程访问随机地址
int idx = random_index[threadIdx.x];
float val = data[idx];  // 非常低效
```

## 2. 共享内存优化

### 2.1 共享内存银行冲突

#### 银行冲突原理
- 共享内存被分为 32 个银行（bank）
- 连续的 4 字节字映射到连续的银行
- 同一 warp 中多个线程访问同一银行会导致冲突

#### 避免银行冲突的策略

**策略 1: Padding**
```cuda
// 原始数组（可能冲突）
__shared__ float tile[32][32];

// 添加 padding 避免冲突
__shared__ float tile[32][32 + 1];  // 添加一个额外列
```

**策略 2: 重新组织数据布局**
```cuda
// 使用转置避免冲突
__shared__ float tile[32][32];
// 访问时转置索引
float val = tile[col][row];  // 而不是 tile[row][col]
```

**策略 3: 使用不同的数据类型**
```cuda
// 使用 64-bit 数据类型减少银行冲突
__shared__ double2 tile[16][16];  // 每个元素占两个银行
```

### 2.2 共享内存使用模式

**模式 1: 数据重用**
```cuda
// 加载数据到共享内存
__shared__ float tile[BLOCK_SIZE][BLOCK_SIZE];
tile[threadIdx.y][threadIdx.x] = global_data[...];
__syncthreads();

// 从共享内存读取数据（多次重用）
float val = tile[...];
```

**模式 2: 数据转置**
```cuda
// 使用共享内存实现高效转置
__shared__ float tile[BLOCK_SIZE][BLOCK_SIZE + 1];  // 添加 padding
tile[threadIdx.y][threadIdx.x] = input[...];
__syncthreads();
output[...] = tile[threadIdx.x][threadIdx.y];  // 转置读取
```

## 3. 全局内存优化

### 3.1 内存合并访问优化

**优化 1: 确保对齐访问**
```cuda
// 确保起始地址对齐到 128-bit (16 字节)
float4* aligned_ptr = (float4*)ptr;
float4 data = aligned_ptr[threadIdx.x];
```

**优化 2: 使用向量化加载**
```cuda
// 使用向量化加载提高带宽利用率
float4 data = *reinterpret_cast<float4*>(ptr + offset);
```

**优化 3: 避免跨步访问**
```cuda
// 重新组织数据布局避免跨步访问
// 原始：列优先存储，行访问
// 优化：行优先存储，行访问
```

### 3.2 内存访问模式优化

**优化 1: 循环分块 (Loop Tiling)**
```cuda
// 将大循环分解为小块
for (int i = 0; i < N; i += BLOCK_SIZE) {
    // 处理一个块
    // 减少全局内存访问次数
}
```

**优化 2: 数据预取 (Prefetching)**
```cuda
// 提前加载下一个块的数据
float next_data = global_data[next_index];
// 处理当前块
// 使用预取的数据
```

**优化 3: 写入合并 (Write Coalescing)**
```cuda
// 确保写入操作也是合并的
output[threadIdx.x] = result;  // 合并写入
```

## 4. 缓存优化

### 4.1 L1 缓存优化

**策略 1: 数据局部性**
```cuda
// 时间局部性：重用数据
float val = data[i];
// 多次使用 val

// 空间局部性：访问相邻数据
for (int j = 0; j < 4; j++) {
    float val = data[i + j];  // 访问相邻元素
}
```

**策略 2: 避免缓存污染**
```cuda
// 使用只读缓存
const float* __restrict__ readonly_data;

// 使用流式访问减少缓存污染
for (int i = 0; i < N; i += BLOCK_SIZE) {
    // 流式处理，不期望缓存重用
}
```

### 4.2 L2 缓存优化

**策略 1: 数据布局优化**
```cuda
// 将频繁访问的数据放在一起
struct alignas(128) CacheLineData {
    float frequently_used[32];
    // 其他数据
};
```

**策略 2: 访问模式优化**
```cuda
// 避免跨 SM 的访问模式冲突
// 使用原子操作时考虑缓存一致性
```

## 5. 常量内存与纹理内存

### 5.1 常量内存优化

**适用场景：**
- 所有线程访问相同的数据
- 数据在 Kernel 执行期间不变

**使用示例：**
```cuda
// 声明常量内存
__constant__ float filter[FILTER_SIZE];

// 从主机端设置数据
cudaMemcpyToSymbol(filter, host_filter, FILTER_SIZE * sizeof(float));

// 在 Kernel 中访问
float val = filter[threadIdx.x];  // 广播访问，高效
```

### 5.2 纹理内存优化

**适用场景：**
- 空间局部性访问模式
- 需要硬件插值
- 只读数据

**使用示例：**
```cuda
// 声明纹理引用
texture<float, 2, cudaReadModeElementType> tex;

// 绑定到数组
cudaBindTextureToArray(tex, array);

// 在 Kernel 中访问
float val = tex2D(tex, u, v);  // 纹理访问，高效
```

## 6. 性能分析工具

### 6.1 NVIDIA Nsight Compute

**关键指标：**
- **内存带宽利用率：** 实际带宽 / 理论带宽
- **缓存命中率：** L1/L2 缓存命中率
- **占用率：** 实际占用率 / 理论最大占用率
- **指令吞吐量：** 每周期执行指令数

**分析步骤：**
1. 收集 Kernel 执行指标
2. 识别性能瓶颈
3. 优化内存访问模式
4. 验证优化效果

### 6.2 NVIDIA Nsight Systems

**关键指标：**
- **Kernel 执行时间：** 总执行时间占比
- **数据传输时间：** 主机-设备传输时间
- **Kernel 启动开销：** 启动延迟
- **并发执行：** 多 Stream 并发

## 7. 平台特定优化

### 7.1 NVIDIA GPU 优化

**Ampere 架构 (SM 80+)：**
- 异步拷贝指令 `cp.async`
- 稀疏矩阵支持
- 第三代 Tensor Core

**Hopper 架构 (SM 90+)：**
- 第四代 Tensor Core
- 线程块集群
- 分布式共享内存

### 7.2 沐曦 MACA 平台优化

**兼容性注意事项：**
- 遵循 CUDA 编程模型
- 注意特定指令支持差异
- 优化内存访问模式以适应 MACA 架构

## 8. 最佳实践总结

### 8.1 内存访问优化
1. **优先使用合并访问模式**
2. **使用向量化加载/存储**
3. **避免跨步和随机访问**
4. **合理使用共享内存减少全局内存访问**

### 8.2 缓存优化
1. **利用数据局部性**
2. **避免缓存污染**
3. **优化数据布局**

### 8.3 平台特定优化
1. **了解目标架构特性**
2. **使用平台特定指令**
3. **遵循平台最佳实践**

### 8.4 性能分析
1. **使用性能分析工具**
2. **识别实际瓶颈**
3. **迭代优化验证**

## 9. 常见性能问题与解决方案

### 9.1 内存带宽不足
**症状：** 内存带宽利用率低
**解决：** 优化访问模式，使用向量化加载

### 9.2 缓存命中率低
**症状：** L1/L2 缓存命中率低
**解决：** 优化数据局部性，调整访问模式

### 9.3 占用率低
**症状：** SM 占用率低
**解决：** 调整线程块大小，减少寄存器使用

### 9.4 指令吞吐量低
**症状：** 指令执行效率低
**解决：** 减少分支，使用向量化指令

## 10. 实际案例

### 10.1 矩阵乘法优化
```cuda
// 使用共享内存分块矩阵乘法
__shared__ float As[BLOCK_SIZE][BLOCK_SIZE];
__shared__ float Bs[BLOCK_SIZE][BLOCK_SIZE];

// 加载数据到共享内存
As[threadIdx.y][threadIdx.x] = A[...];
Bs[threadIdx.y][threadIdx.x] = B[...];
__syncthreads();

// 使用共享内存计算
for (int k = 0; k < BLOCK_SIZE; k++) {
    C += As[threadIdx.y][k] * Bs[k][threadIdx.x];
}
```

### 10.2 卷积优化
```cuda
// 使用共享内存缓存输入数据
__shared__ float input_tile[TILE_HEIGHT + FILTER_HEIGHT - 1][TILE_WIDTH + FILTER_WIDTH - 1];

// 加载输入数据（包括 halo 区域）
// 使用共享内存进行卷积计算
```

### 10.3 归约优化
```cuda
// 使用共享内存进行高效归约
__shared__ float sdata[BLOCK_SIZE];

// 第一步：线程内归化
float sum = 0;
for (int i = threadIdx.x; i < N; i += BLOCK_SIZE) {
    sum += data[i];
}
sdata[threadIdx.x] = sum;
__syncthreads();

// 第二步：块内归化
for (int s = BLOCK_SIZE / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
        sdata[threadIdx.x] += sdata[threadIdx.x + s];
    }
    __syncthreads();
}
```