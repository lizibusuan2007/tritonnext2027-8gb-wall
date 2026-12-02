#!/usr/bin/env python3
"""
E1 兼容性探测：逐级测试 Triton 在本机是否可用，把结果追加进 JSONL。

用法:
    python e1_probe.py --label "pytorch2.x+cu128+bundled-triton"

设计原则:
  - 每一级独立失败，失败不中断，报错原文完整记录（失败也是实验数据）。
  - 版本信息全部现场采集，不假设。
  - 输出可直接拼成论文里那张兼容性矩阵。
"""

import argparse
import json
import os
import platform
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

# 让 CUDA 报错准确落在出错的那次 launch 上（探测阶段宁可慢一点）
os.environ.setdefault("CUDA_LAUNCH_BLOCKING", "1")

ERR_LIMIT = 3000


def safe(fn, default=None):
    try:
        return fn()
    except Exception:
        return default


def err_block(exc: BaseException) -> dict:
    tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    return {
        "error_type": type(exc).__name__,
        "error_msg": str(exc)[:ERR_LIMIT],
        "traceback_tail": tb[-ERR_LIMIT:],
    }


def collect_platform() -> dict:
    info = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "platform_system": platform.system(),
        "platform_release": platform.release(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "executable": sys.executable,
    }

    # 是否在 WSL 里
    proc_version = ""
    p = Path("/proc/version")
    if p.exists():
        proc_version = safe(lambda: p.read_text(errors="replace").strip(), "")
    info["proc_version"] = proc_version[:300]
    info["is_wsl"] = "microsoft" in proc_version.lower() or bool(
        os.environ.get("WSL_DISTRO_NAME")
    )
    info["wsl_distro"] = os.environ.get("WSL_DISTRO_NAME", "")

    # 驱动 / 卡
    def smi(query: str) -> str:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader"],
            capture_output=True,
            timeout=20,
        )
        if out.returncode != 0:
            return f"<rc={out.returncode}>"
        return out.stdout.decode("utf-8", errors="replace").strip()

    info["driver_version"] = safe(lambda: smi("driver_version"), "")
    info["gpu_name"] = safe(lambda: smi("name"), "")
    info["gpu_vram_mib_smi"] = safe(lambda: smi("memory.total"), "")

    # --query 里没有可靠的 CUDA 版本字段，改从 nvidia-smi 头部解析
    def smi_cuda_header() -> str:
        out = subprocess.run(["nvidia-smi"], capture_output=True, timeout=20)
        txt = out.stdout.decode("utf-8", errors="replace")
        m = re.search(r"CUDA (?:UMD )?Version:\s*([\d.]+)", txt)
        return m.group(1) if m else ""

    info["cuda_version_driver"] = safe(smi_cuda_header, "")
    return info


def collect_stack() -> dict:
    info = {}
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["torch_cuda_build"] = torch.version.cuda
        info["torch_hip_build"] = getattr(torch.version, "hip", None)
        info["torch_cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["device_count"] = torch.cuda.device_count()
            cap = torch.cuda.get_device_capability(0)
            info["device_capability"] = list(cap)
            p_ = torch.cuda.get_device_properties(0)
            info["device_name"] = p_.name
            info["vram_total_bytes"] = int(p_.total_memory)
            info["vram_total_gib"] = round(p_.total_memory / 1024**3, 2)
            info["multi_processor_count"] = getattr(p_, "multi_processor_count", None)
            free, total = torch.cuda.mem_get_info()
            info["vram_free_gib_at_start"] = round(free / 1024**3, 2)
            info["torch_arch_list"] = list(getattr(torch.cuda, "get_arch_list", lambda: [])())
    except BaseException as exc:  # noqa: BLE001
        info["torch_import"] = {"ok": False, **err_block(exc)}

    try:
        import triton

        info["triton_version"] = getattr(triton, "__version__", "<unknown>")
        info["triton_file"] = safe(lambda: triton.__file__, "")
    except BaseException as exc:  # noqa: BLE001
        info["triton_import"] = {"ok": False, **err_block(exc)}

    return info


def run_ladder(tests: list) -> list:
    """tests: [(name, fn, description)]"""
    results = []
    for name, fn, desc in tests:
        t0 = time.time()
        rec = {"test": name, "desc": desc}
        try:
            detail = fn()
            rec.update(status="ok", elapsed_s=round(time.time() - t0, 3))
            if detail is not None:
                rec["detail"] = detail
        except BaseException as exc:  # noqa: BLE001
            rec.update(status="fail", elapsed_s=round(time.time() - t0, 3))
            rec.update(err_block(exc))
        results.append(rec)
        mark = "✅" if rec["status"] == "ok" else "❌"
        print(f"  {mark} {name:<28} {rec['elapsed_s']:>7.2f}s", flush=True)
        if rec["status"] == "fail":
            first = rec["error_msg"].strip().splitlines()
            print(f"       └─ {first[0][:160] if first else ''}", flush=True)
    return results


def build_tests():
    import torch
    import triton
    import triton.language as tl

    tests = []

    # ---- T2 最简 elementwise：验证 JIT 全链路（编译→launch→结果） ----
    @triton.jit
    def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask)
        y = tl.load(y_ptr + offs, mask=mask)
        tl.store(out_ptr + offs, x + y, mask=mask)

    def t_elementwise():
        n = 1 << 20
        x = torch.randn(n, device="cuda")
        y = torch.randn(n, device="cuda")
        out = torch.empty_like(x)
        BLOCK = 1024
        grid = (triton.cdiv(n, BLOCK),)
        add_kernel[grid](x, y, out, n, BLOCK=BLOCK)
        torch.cuda.synchronize()
        ok = bool(torch.allclose(out, x + y, atol=1e-5))
        return {"match": ok, "n": n, "block": BLOCK}

    tests.append(("T2_elementwise_jit", t_elementwise, "最简 kernel 编译+执行+数值校验"))

    # ---- T3 fp32 tl.dot：验证 MMA / tensor core 路径 ----
    @triton.jit
    def matmul_kernel(
        a_ptr, b_ptr, c_ptr, M, N, K,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        rk = tl.arange(0, BLOCK_K)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k in range(0, K, BLOCK_K):
            a = tl.load(a_ptr + rm[:, None] * K + (rk[None, :] + k))
            b = tl.load(b_ptr + (rk[:, None] + k) * N + rn[None, :])
            acc += tl.dot(a, b)
        tl.store(c_ptr + rm[:, None] * N + rn[None, :], acc)

    def _run_matmul(dtype, label):
        M = N = K = 256
        BM = BN = 64
        BK = 64
        a = torch.randn(M, K, device="cuda", dtype=dtype)
        b = torch.randn(K, N, device="cuda", dtype=dtype)
        c = torch.empty(M, N, device="cuda", dtype=torch.float32)
        grid = (M // BM, N // BN)
        matmul_kernel[grid](a, b, c, M, N, K, BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK)
        torch.cuda.synchronize()
        ref = (a.float() @ b.float())
        max_err = float((c - ref).abs().max())
        return {"dtype": label, "match_atol_1e-2": bool(max_err < 1e-2), "max_abs_err": max_err}

    def t_dot_fp32():
        return _run_matmul(torch.float32, "fp32")

    def t_dot_bf16():
        return _run_matmul(torch.bfloat16, "bf16")

    tests.append(("T3_dot_fp32", t_dot_fp32, "tl.dot fp32（MMA 路径）"))
    tests.append(("T4_dot_bf16", t_dot_bf16, "tl.dot bf16（Blackwell 张量核主路径）"))

    # ---- T5 autotune：验证搜索机制 + 不可行配置的静默剪枝 ----
    @triton.autotune(
        configs=[
            triton.Config({"BLOCK": 256}, num_warps=4),
            triton.Config({"BLOCK": 4096}, num_warps=8),  # 很可能超 smem/资源被剪掉
        ],
        key=["n"],
    )
    @triton.jit
    def reduction_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
        offs = tl.arange(0, BLOCK)
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        acc = tl.load(x_ptr + offs, mask=offs < n, other=0.0)
        tl.store(out_ptr, tl.sum(acc))

    def t_autotune():
        n = 4096
        x = torch.randn(n, device="cuda")
        out = torch.zeros(1, device="cuda")
        reduction_kernel[(1,)](x, out, n)
        torch.cuda.synchronize()
        cache = getattr(reduction_kernel, "cache", {})
        chosen = []
        for k_, cfg in cache.items():
            chosen.append(str(cfg))
        return {
            "num_configs_declared": 2,
            "feasible_configs_seen": len(chosen),
            "pruned_silently": 2 - len(chosen),
            "chosen": chosen,
        }

    tests.append(("T5_autotune", t_autotune, "autotune 搜索 + 不可行配置剪枝行为"))

    # ---- T6 显存观测：E2 的测量底座 ----
    def t_mem_track():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        big = torch.empty(int(2 * 1024**3 // 4), dtype=torch.float32, device="cuda")
        peak = torch.cuda.max_memory_allocated()
        del big
        torch.cuda.empty_cache()
        return {
            "peak_allocated_gib": round(peak / 1024**3, 3),
            "reset_peak_works": peak > 1.5 * 1024**3,
            "vram_total_gib": round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2),
        }

    tests.append(("T6_mem_tracking", t_mem_track, "显存峰值统计（2GiB 分配）"))

    return tests


def verdict(rec: dict) -> str:
    tests = {t["test"]: t["status"] for t in rec.get("tests", [])}
    if tests.get("T2_elementwise_jit") != "ok":
        return "不可用：连最简 kernel 都跑不通，退到 Plan B（换卡或换环境组合）"
    bad = [k for k, v in tests.items() if v != "ok"]
    if not bad:
        return "满血：T2–T6 全通，可以直接进 E2 扫描"
    if "T3_dot_fp32" in bad or "T4_dot_bf16" in bad:
        return "半可用：elementwise 能跑但 tl.dot 挂了 —— 这正是很有价值的兼容性数据点"
    return f"可用但有缺口：{', '.join(bad)}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="unlabeled", help="这次组合的名字，如 pytorch2.9+cu128+triton3.5")
    ap.add_argument("--out", default="data/e1_matrix.jsonl")
    args = ap.parse_args()

    print("\n=== E1 兼容性探测 ===")
    print(f"label: {args.label}\n")

    rec = {"label": args.label, "platform": collect_platform()}
    print("[ 环境 ]")
    for k, v in rec["platform"].items():
        if k in ("proc_version",):
            continue
        print(f"  {k:<22} {v}")

    print("\n[ 软件栈 ]")
    stack = collect_stack()
    rec["stack"] = stack
    for k, v in stack.items():
        if isinstance(v, dict):
            print(f"  {k:<22} FAILED ({(v.get('error_type') or '')})")
        else:
            print(f"  {k:<22} {v}")

    # 先决条件：没有可用 GPU 就不要往后跑
    if not stack.get("torch_cuda_available", False):
        rec["tests"] = []
        rec["verdict"] = "GPU 不可用（torch.cuda.is_available()=False）—— 先修驱动/直通，不是 Triton 的问题"
        print(f"\n结论：{rec['verdict']}")
    else:
        print("\n[ 逐级测试 ]")
        try:
            rec["tests"] = run_ladder(build_tests())
        except BaseException as exc:  # noqa: BLE001
            rec["tests"] = [{"test": "build_tests", "status": "fail", **err_block(exc)}]
            print(f"  ❌ 测试构建失败: {type(exc).__name__}: {exc}")
        rec["verdict"] = verdict(rec)
        print(f"\n结论：{rec['verdict']}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"\n已写入: {out.resolve()}")
    print("把这个文件（或终端截图）发回来即可。\n")


if __name__ == "__main__":
    main()
