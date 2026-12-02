# 扫描结果摘要

数据量：369 条


## 1 两堵墙各砍掉多少

| kernel | 配置数 | ok | OOR(片上) | OOM(全局) | ERR | 可行率 |
|---|---|---|---|---|---|---|
| attention | 60 | 51 | 9 | 0 | 0 | 85.0% |
| matmul | 237 | 204 | 33 | 0 | 0 | 86.1% |
| softmax | 18 | 18 | 0 | 0 | 0 | 100.0% |
| vec_add | 54 | 54 | 0 | 0 | 0 | 100.0% |

## 2 每个规模的最优配置（oracle 参照）

| kernel | shape | 最优配置 | 指标 | 峰值显存 MiB |
|---|---|---|---|---|
| attention | seq512_d64 | 32x64_s4_w4 | 5.41 TFLOPS | 168 |
| attention | seq1024_d64 | 32x64_s4_w4 | 14.43 TFLOPS | 169 |
| attention | seq2048_d64 | 64x64_s4_w4 | 29.02 TFLOPS | 170 |
| matmul | 1024^3 | 256x64x32_s3_w8 | 34.09 TFLOPS | 8 |
| matmul | 2048^3 | 64x128x32_s2_w4 | 41.75 TFLOPS | 40 |
| matmul | 4096^3 | 256x128x64_s3_w8 | 43.14 TFLOPS | 168 |
| softmax | 4096x1024 | B1024_w4 | 327.4 GB/s | 32 |
| softmax | 8192x2048 | B8192_w8 | 318.5 GB/s | 128 |
| softmax | 16384x4096 | B4096_w4 | 293.3 GB/s | 512 |
| vec_add | n=4194304 | B1024_w4 | 331.6 GB/s | 48 |
| vec_add | n=16777216 | B4096_w8 | 339.2 GB/s | 192 |
| vec_add | n=67108864 | B4096_w2 | 304.9 GB/s | 768 |

## 3 可行性解析判据的准确率

判据形式：`est_smem = (BM·BK + BK·BN)·dtype·stages`（attention 用 `(BN·D + BM·D)·dtype·stages`）
若 `est_smem > S*` 则预测为 OOR。下表给出使准确率最高的 S*。

| kernel | S* (KiB) | 准确率 | OOR precision | OOR recall | TP/FP/FN/TN |
|---|---|---|---|---|---|
| matmul | 152.0 | 100.0% | 100.0% | 100.0% | 33/0/0/204 |
| attention | 112.0 | 100.0% | 100.0% | 100.0% | 9/0/0/51 |

## 4 若提前跳过不可行配置，能省多少编译时间

- 全部配置的编译+运行墙钟时间：**57.6 s**
- 其中花在不可行（OOR）配置上的：**3.1 s**（42 条，占 5.4%）
- 也就是说，一条准确的判据能省掉约 **3 秒**的等待，占整个调参过程的 5.4%
