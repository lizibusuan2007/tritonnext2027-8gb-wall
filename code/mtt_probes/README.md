# AMD 卡实验包（第三家厂商）

目标：在 **AMD GPU** 上重跑我们那 369 个配置，检验「读预算 → 写闭式 → 比大小」这套方法
在第三家厂商是否成立。

这份包里有三样：

| 文件 | 作用 |
|---|---|
| `PREREG.md` | **跑之前先写下的预测**（预注册）。跑完不改，拿来对账 |
| `01_probe.py` | 探针：量 LDS 预算、检验 `s−1` 系数、抓报错原文（10 分钟） |
| `02_sweep.py` | 全扫：369 个配置，字段与 `sweep.jsonl` 完全一致 |

---

## 一、先把环境配好

租一台 AMD GPU 实例，装 ROCm + PyTorch + Triton：

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/rocm6.2
pip install triton numpy
```

验一下：

```bash
python -c "import torch, triton; print(torch.cuda.get_device_name(0)); \
print(torch.version.hip, triton.__version__)"
```

应看到 MI300X / MI250 / RX 7900 XTX 之类的设备名，以及 ROCm 版本。

> PyTorch 在 ROCm 上把 HIP 接口映射成 `torch.cuda.*`，所以我们的脚本里
> `device="cuda"` 不用改——**这是真的，不是将就**。

## 二、先跑探针（10 分钟）

```bash
python 01_probe.py
```

它会做三件事，并把结果写进 `probe_amd.json`：

1. **在 num_stages=2 下扫 BK**。因为 `s−1 = 1`，此刻式子里没有系数，
   边界落在哪就把 LDS 预算直接量出来。
2. **在 num_stages=4 下再扫一遍**。这一步才检验「`s−1` 能不能迁移」。
3. 故意超配一次，**抓报错原文**——AMD 后端的措辞和 NVIDIA 不一样，
   这个原文比数字更值钱。

跑完把 `probe_amd.json` 发回来，我看结果决定要不要跑全扫。

## 三、再跑全扫（约 30–60 分钟）

先冒烟，别直接上全网格：

```bash
python 02_sweep.py --quick --out data/sweep_amd_quick.jsonl
```

确认能跑通、字段正常，再跑全量：

```bash
python 02_sweep.py --out data/sweep_amd.jsonl
```

字段与笔记本上的 `sweep.jsonl` 完全一致：`kernel / shape / config / status /
wall_s / metric_value / error`。

顺便记一份设备信息：

```bash
python -c "import torch,json; p=torch.cuda.get_device_properties(0); \
print(json.dumps({'name':p.name,'gib':p.total_memory/2**30,\
'gfx':getattr(p,'gcnArchName',None)},default=str))" > device.json
```

## 四、要发回来的四样

```
probe_amd.json      探针输出
device.json         设备名 / gfx 架构
sweep_amd.jsonl     全扫 369 条（或 quick 版先发）
一条报错原文        完整的 OutOfResources 措辞
```

拿到之后我做的事：按 AMD 的预算和（可能不同的）系数重算预测，
和实测逐条比对，给出第三家厂商的结论。

---

## 租哪里（以官网为准，价格会变）

| 渠道 | 卡型 | 说明 |
|---|---|---|
| **AMD Developer Cloud** | MI300X | AMD 官方，开发者可申请免费额度；需排队审批 |
| **Azure** | MI300X（`ND96isr MI300X v5`） | 按小时计费；适合短期 |
| **Oracle Cloud** | MI300X（`BM.GPU.MI300X.8`） | 同样按小时 |
| 国内平台 | RX 7900 XTX 较少见 | 需要现查；国产 GPU（沐曦/天数）**不是 AMD**，不能算第三家 |

**选型建议**：优先 MI300X / MI250（CDNA，有 LDS 概念、文档全）；
退而求其次 RX 7900 XTX（RDNA3，Triton 也支持，但 LDS 行为可能不同）。

**别租**：老的 Vega（gfx9xx），ROCm 与 Triton 版本容易对不上。

---

## 三个已知的坑（先看再跑）

1. **`num_warps` 的语义在 AMD 上不同**：wavefront 是 64 线程（NVIDIA 是 32）。
   所以记录里的 `w4 / w8` 两家不可比。**但这不影响「预算 vs 需求」这条判据**，
   只影响吞吐那一列。报告里要写明。
2. **不要静默改 dtype**：若 bf16 报错，退回 fp16 并在记录里标注。
3. **跑完就停机**：按小时计费，别忘。

---

## 一句话

这次要回答审稿人的一句话：

> 你只有两块器件（NVIDIA + 昇腾），凭什么说「方法可迁移」？

第三块卡跑出来，无论结果是不是符合 `PREREG.md` 里的预测，这句话都有答案了。
