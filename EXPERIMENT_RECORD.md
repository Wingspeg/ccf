# THPC 返修实验记录

稿件：THPC-D-24-00063R1《A Converging Scheduling Framework of Intelligent Computing and Supercomputing for Computing Power Networks》
记录生成时间：2026-12-09 02:30（本机时间）
服务器：`leosue@10.0.0.1`，产物根目录 `~/ccf-repro-20261208/`，代码 `~/ccf-code-project/code/`

## 0. 两个截止日

| 事项 | 日期 |
|---|---|
| **交导师** | **2026-12-11（周五）** ← 实际约束 |
| 投稿截止 | 2026-12-23 |

## 1. 实验链定义

七方法：`ours` `secure_load` `secure_first_fit` `secure_random_fit` `secure_locality` `rubick` `espresso`

数据：`~/ccf-paper-v2/data/window_00_only`，388,133 任务 / 1,897 机器（Alibaba GPU trace v2020）

`SCENARIOS = {"low": (0.10, 0.75), "medium": (0.30, 0.50), "high": (0.50, 0.25)}` =（敏感任务占比, 可信机器占比）。论文用 `high`。

所有波次共用默认 `--seed 0 --scenario high --machine-fraction 1.0 --arrival-scale 1.0`，各自只覆盖一个轴：

| 波次 | 覆盖的轴 | 完整参数 |
|---|---|---|
| `m66_05` | 失效 5% | `--failure-seed 1 --failure-fraction 0.05 --failure-start 0.3 --failure-end 0.6` |
| `m66_15` | 失效 15% | `--failure-seed 1 --failure-fraction 0.15 --failure-start 0.3 --failure-end 0.6` |
| `e1_medium` | 场景 medium | `--scenario medium` |
| `e1_medium/ablation` | 消融 | `no_trusted_sharing_protection` + `--scenario medium` |
| `e2_seed1` | 种子 | `--seed 1` |
| `e2_seed2` | 种子 | `--seed 2` |
| `e3_as05` | 到达率 | `--arrival-scale 0.5` |

两条 runner 路径必须分别接（新增维度时容易漏）：
- `ours` 与四个 `secure_*` 走 `run_single_method_parallel.py`（FusedReplay）
- `rubick` / `espresso` 走 `run_sota_baselines.py`（独立路径，且**硬编码论文模型** 2.0/0.5/2.0，不是 `pilot_model()`）

## 2. 覆盖盘点（2026-12-11 00:45 UTC 巡检逐格现读复核）

| 波次 | 完成 | 缺口 |
|---|---|---|
| `m66_05` | **7/7** | — |
| `m66_15` | **7/7** | — |
| `e1_medium` | **7/7** | —（`secure_locality` 12-09 07:07 补跑成功，52.0 min 一次过，sha `a20e7907f98c`） |
| `e1_medium/ablation` | **OK** | —（实际路径 `e1_medium/ablation/no_trusted_sharing_protection`，无 window_00 层） |
| `e2_seed1` | **7/7** | — |
| `e2_seed2` | **7/7** | — |
| `e3_as05` | **7/7** | —（secure_locality 12-11 00:40 完成，1261.3 min，sha `b324d083a416`；ours 12-10 06:44，1468.8 min；secure_first_fit 05:12、secure_random_fit 05:24、secure_load 03:39 均 attempt 1） |

返修链合计 **42/42 格**完成 + 消融完成。补跑日志 `2026-12-11_00:40:57 REPAIR QUEUE DONE missing=0`；12-11 00:45 UTC 巡检独立逐格 `check_case.py` 复核：42 格 + 消融全部 OK，extract_metrics 现读 passed=42 missing=0。

校验口径：`probe/check_case.py` = `complete.json` 的 `audit == passed` + `assignments.csv` 实测 sha256 与记录值一致 + `protocol.json` 存在。

## 3. 结果（全部取自产物，非回忆）

### 3.1 0% 失效基线（388,133 任务，scenario=high，seed=0）

| 方法 | 被拒 | mean_wait | p95 | assignments sha12 | 来源 |
|---|---|---|---|---|---|
| **ours** | **1321** | 0.930 | 0.0 | `d9763d31596e` | `verify_m66/00/full`（闸门） |
| secure_locality | 1394 | 1.024 | 0.0 | `197bc3784bf0` | `ccf-paper-v2/results/parallel_window00` |
| secure_load | 1529 | 1.077 | 0.0 | `0ddb191ef462` | 同上 |
| secure_first_fit | 2128 | 3.287 | 0.0 | `00f2fe6b06ec` | 同上 |
| secure_random_fit | 3223 | 3.473 | 0.0 | `03e5e494e973` | 同上 |
| rubick | 3799 | 5.478 | 12.5 | `6228b9ae9816` | `ccf-paper-v2/results/sota_window00` |
| espresso | 4461 | 3.928 | 0.0 | `c86c9091da73` | 同上 |

**⚠ 必须注意的两点：**

1. `parallel_window00/ours` 另有一份 0% 结果，被拒 **1393**、sha `9820425cb08e`——**不要和上面的 1321 混用**。原因是模型权重不同：`parallel_window00/ours` 用 `pilot_model()`（graph/behavior/cabin = 1/1/1），闸门那格用论文模型（2.0/0.5/2.0）。论文的 0% ours 应取 **1321**。
2. 闸门那格的 `protocol.json` 里 `code_hashes` 是**空的** `{}`，而 `parallel_window00` 的有 9 个文件哈希。记录口径不一致，属已知缺陷。
3. 四个 `secure_*` 的 0% 数字来自 `parallel_window00`（pilot 模型那批）。它们是否受 graph/behavior/cabin 权重影响**未验证**——若受影响，0% 表就是混口径。**这是待核项。**

### 3.2 M66 失效三档（被拒数）

| 方法 | 0% | 5% | 15% |
|---|---|---|---|
| **ours** | **1321** | **1651** | **2813** |
| secure_locality | 1394 | 1779 | 3071 |
| secure_load | 1529 | 1831 | 2928 |
| secure_first_fit | 2128 | 3057 | 5094 |
| secure_random_fit | 3223 | 3771 | 5735 |
| rubick | 3799 | 4523 | 7291 |
| espresso | 4461 | 4955 | 8683 |

三档全部单调；ours 在每一档都最低。15% 档 `secure_load`(2928) 反超 `secure_locality`(3071)，这两个基线之间的顺序发生翻转。

失效规模：`m66_05` 机器停机 95 / 中止放置 212–292；`m66_15` 机器停机 285 / 中止放置 787–834。

### 3.3 等待时间（15% 档）——只报被拒数会藏掉代价

| 方法 | 被拒 | mean_wait | p95 |
|---|---|---|---|
| ours | 2813 | **43.262** | 0.0 |
| secure_load | 2928 | 45.432 | 0.0 |
| secure_first_fit | 5094 | 44.441 | 0.0 |
| secure_random_fit | 5735 | 44.140 | 0.0 |
| secure_locality | 3071 | 38.889 | 0.0 |
| rubick | 7291 | **6.606** | 15.6 |
| espresso | 8683 | **5.005** | 0.0 |

ours 用等待换低拒绝。P95=0.0 是已知待解项（M27）。

### 3.4 e1_medium（medium 场景）——负结果

| 方法 | 被拒 | 敏感 | 普通 | mean_wait |
|---|---|---|---|---|
| **ours** | **408** | 115 | 293 | 0.020 |
| secure_load | 457 | 134 | 323 | 0.021 |
| secure_first_fit | **0** | 0 | 0 | 0.0 |
| secure_random_fit | 90 | 63 | 27 | 0.007 |
| secure_locality | 缺 | — | — | — |
| rubick | 326 | 104 | 222 | 2.506 |
| espresso | 227 | 69 | 158 | 0.004 |

**medium 档 `secure_first_fit` 被拒 0，优于 ours 的 408**，且 ours 的 408 里有 293 是普通任务。假设机制：可信容量充裕时 trusted-sharing 保护（`static_reserve=0.5`）变成纯成本。`no_trusted_sharing_protection` 消融已跑完（exit=0）可用于检验，**尚未分析**。

### 3.5 e2_seed1 / e2_seed2（种子稳健性，被拒数）

| 方法 | seed0(high) | seed1 | seed2 |
|---|---|---|---|
| ours | 1321 | 1893 | 1924 |
| secure_locality | 1394 | 1945 | 2243 |
| secure_load | 1529 | 2200 | 2208 |
| secure_first_fit | 2128 | 3576 | 3813 |
| secure_random_fit | 3223 | 4338 | 4148 |
| rubick | 3799 | 5500 | 5359 |
| espresso | 4461 | 6097 | 5554 |

### 3.6 e3_as05（到达率 ×2）——**7/7 齐（12-11 00:40 locality 完成，REPAIR QUEUE DONE missing=0；42 格+消融逐格 check_case 全 OK）**

| 方法 | 被拒 | 占比 | mean_wait | p95 | comm(Ms) | 耗时 |
|---|---|---|---|---|---|---|
| secure_load | 39641 | 10.21% | 26.078 | 237.6 | 6.035 | 1284.0 min |
| ours | 40149 | 10.34% | 26.247 | 239.2 | 4.603 | 1468.8 min |
| secure_locality | 40277 | 10.38% | 26.201 | 237.6 | 3.200 | 1261.3 min |
| secure_random_fit | 42041 | 10.83% | 28.606 | 245.1 | 6.484 | 1337.4 min |
| secure_first_fit | 44034 | 11.35% | 30.030 | 248.9 | 6.282 | 1376.6 min |
| rubick | 47021 | 12.11% | 17.430 | 150.0 | 5.796 | 102.6 min |
| espresso | 48251 | 12.43% | 18.001 | 162.3 | 4.866 | 51.3 min |

**过载档排序：load < ours(+508) < locality(+128) < random < first_fit < rubick < espresso。** CCF 第 2：输 load 拒+等待（微幅）、赢 load 通信 24%；赢 locality 拒 128、输通信。**已写入论文 6.10 `sec:overload` + Table 12（12-11），Limitations/摘要/结论同步；消融顺延 Table 13；19 页。**

其余 5 个 FusedReplay 方法**全部撞上 `run_multi_window.py:89` 写死的 `timeout=14400`（4 小时）被 kill**，只留下 `protocol.json`，无部分结果，白烧约 20 核小时。该超时是按 high 场景最大实测（192.7 分钟）定的，as=0.5 下不够。

as=0.5 下被拒率约 12%，是平时的十倍以上——该工况系统已严重过载。rubick 的耗时是平时（14–19 分钟）的 5.4–7.3 倍，说明 FusedReplay 的真实耗时远超 4 小时，具体未知（runner 不写进度文件）。

## 4. 证据强度分层

**有重跑逐字节一致证明（确定可信）——共 5 格：**

| 格 | 原始 sha12 | 重跑 sha12 |
|---|---|---|
| 0% ours（闸门） | `d9763d31596e` | 一致 |
| 0% secure_load | `0ddb191ef462` | `0ddb191ef462` |
| 0% rubick | `6228b9ae9816` | `6228b9ae9816` |
| 0% espresso | `c86c9091da73` | `c86c9091da73` |
| m66_05 / ours | `efcae58db90a` | `efcae58db90a` |
| e1_medium / secure_first_fit | `87e207a6a985` | `87e207a6a985`（12-10 重跑 37.2min，新树 `~/ccf-verify-medium-ff/`，check_case OK；**medium 全 0 拒绝钉死为可复现真全接受**） |

**其余全部格子只有 audit + 哈希自洽。** 返修链 34 个已完成格子里只有 `m66_05/ours` 一格有重跑比对。

自洽校验的盲区：位翻转若发生在计算中途（写盘之前），`complete.json` 记的哈希和 `assignments.csv` 会**同时错且自洽**，`check_case.py` 抓不到。只有重跑比对才算证明。

## 5. 事故记录（时间线）

| 时间 | 事件 |
|---|---|
| 12-08 10:01–12:30 | `m66_05` 首轮：rubick / espresso 失败，波次后补跑成功 |
| 12-08 12:30–15:37 | `m66_15` 首轮：ours GPF（错误串为空）、rubick / espresso 失败；ours 带 faulthandler 重跑 155.3 分钟成功 |
| 12-08 15:37–17:26 | `e1_medium`：secure_locality GPF 崩溃 → **至今仍缺** |
| 12-08 17:26–19:03 | `e1_medium ablation` 完成 exit=0 |
| 12-08 19:03 | **我的补丁导致三波 0/7**：`["-X","faulthandler"] + cmd` 把解释器参数放在 `sys.executable` 之前，`subprocess` 把 argv[0] 当程序 → `FileNotFoundError: '-X'`。修成 `[cmd[0], "-X", "faulthandler"] + cmd[1:]`。删空目录后重跑，无数据损失 |
| 12-08 19:04–22:17 | `e2_seed1` 重跑：secure_locality、secure_load 各 signal 11，自动重试 1/2 后成功 → 7/7 |
| 12-08 22:17–12-09 01:21 | `e2_seed2` 无失败 → 7/7 |
| 12-09 01:21– | `e3_as05` 运行中（8 并行） |
| 12-09 05:21 | 主队列 `queue_revision.sh` `ALL DONE`；5 个 FusedReplay 的 `e3_as05` 全部撞 `run_multi_window.py:89` 的 4h 硬超时 |
| 12-09 06:15– | 补跑队列 `queue_repair_par.sh`（4 并行、无超时） |
| 12-09 07:07 | `e1_medium/secure_locality` 补跑成功（52.0 min，attempt 1） |
| 12-09 08:10 | 双跑比对队列 `queue_verify_par.sh` 挂上，闸门按 PID 等补跑队列结束（见 8.3） |
| 12-10 白天 | 用户拍板：双跑/followup 延后到交导师（12-11）之后，旧双跑进程 4124838 已停 |
| 12-11 00:40 | `e3_as05/secure_locality` 完成（1261.3 min，attempt 1，sha `b324d083a416`）；补跑日志 `REPAIR QUEUE DONE missing=0`，REPAIRED 共 6 全 attempt 1，全程无 FAILED/GAVE UP/signal |

**教训：改 runner / 子进程参数后必须先做一次真实小调用验证再同步。** 那次补丁只在该波次跑到时才暴露，因为运行中的波次用的是内存里的旧代码。

**崩溃根因不是调度器 bug**：崩溃点是纯 Python 的 `dict.clear()`（`fused_scheduler.py:285` `_invalidate_edge_cache`）和 `dict[key]`（`:345` `_choose`），逻辑错误不可能让它们 segfault。

## 6. 硬件调查（结论：归因未定）

**已排除：**
- 不是 OOM —— dmesg 零条 `Out of memory` / `oom-kill`；当时 117 GB 空闲，现 101 GB 可用
- 不是过热 —— CPU 78°C，规格内，无降频/热节流记录
- 无 CPU 硬错误 —— dmesg 无 MCE / hardware error
- 不是逻辑 bug —— 同输入同代码，崩一次、重试即成功（确定性 bug 会每次崩）

**观察到的：**
- 4 次解释器 GPF（signal 11），dmesg 记为 `traps: python3[...] general protection fault`（**注意内核记的是 general protection fault，grep "segfault" 会漏**）
- 另有两个无关程序也异常死亡：`libdgl.so` 里 python GPF 两次、`beam.smp` invalid opcode 一次（dmesg 只保留 15 天 19 小时，11-23 开机）
- memtester 整轮（16 GB，全部模式）**只抓到 1 次孤立单比特翻转**：`Block Sequential: 0xf9f979f9f9f9f9f9 != 0xf9f9f9f9f9f9f9f9 at offset 0x00000000f8066e18`。其余模式全 ok。**这个量级不支持"内存条坏了"**
- 内存：4×32 GB KingBank DDR4，**跑在 3600 MT/s（超出 DDR4 JEDEC 的 3200，即 XMP 开着）**，非 ECC（`Error Correction Type: None`）
- BIOS：AMI 0810，2023-02-22 —— 早于 Intel 给 13/14 代酷睿的稳定性微码补丁
- 崩溃时负载：load 8.10，CPU 5.3 GHz 满睿频

**当前判断**：最符合的是**新工况下的边际不稳定**——这台机器稳定跑了三年，但 12-07 起第一次连续三天跑 7–8 个 GB 级堆的 FusedReplay 进程。不是"硬件损坏"。候选按可修性：XMP 3600 超 JEDEC（BIOS 降频，零成本，需重启）→ BIOS 微码太旧（有变砖风险）→ CPU/IMC 边际 → DRAM 单个单元。

**memtester 只能测 DRAM，测不到 CPU 内部**，所以它通过不代表 CPU 没问题。

## 7. 工具与脚本

本地 `/Volumes/code/ccf/code/probe/`，已同步到服务器 `~/ccf-code-project/code/probe/`：

| 脚本 | 用途 |
|---|---|
| `check_case.py` | 单格校验：audit + assignments.csv 哈希 + protocol.json |
| `extract_metrics.py` | 按 `<base>/<wave>/window_00/<method>` 批量导出指标 |
| `extract_legacy.py` | 按 `<root>/<method>/<method>` 导出旧结果树（0% 基线用） |
| `dump_cases.py` | 按 `label=path` 导出指定格，用于比对重跑 |
| `case_digest.py` | 一行摘要 `记录sha 实际sha 被拒数`，双跑比对用（同时比 complete.json 声称值、assignments.csv 实测值、头条数字） |
| `cost_estimate.py` | 按 `complete.json` 汇总每格实测耗时，用于给补跑/双跑队列定规模 |
| `queue_repair_par.sh` | 4 并行补跑队列（**正在跑**） |
| `queue_verify_par.sh` | 4 并行双跑比对队列（**已挂，闸门等补跑队列结束**） |
| `smoke_verify.sh` | 双跑队列的 smoke：2000 任务正反两臂验证 |
| `monitor_revision.sh` | 链监控（读 `progress.json` 有 300s mtime 门槛） |

`queue_repair_par.sh` 的验证：`REPAIR_JOBS=4` 限流器单独测过（7 任务并发上限实测正好 4）；用 20 任务前缀真实跑过 7 方法，全部一次补成功，第二轮扫出 0 缺口。

## 8. 当前状态（2026-12-11 01:45 UTC 巡检：**补跑收尾完成，42/42 + 消融全 OK，盘点表见 8.4**）

- **12-11 01:45 UTC 巡检**：状态与 01:15 收尾复核一致——日志 `2026-12-11_00:40:57 REPAIR QUEUE DONE missing=0`，REPAIRED 计 6、FAILED/GAVE UP/signal 计 0；pgrep 无队列本体（仅匹配巡检自身命令串）、ps 无 runner 残留；磁盘 15%（250G/1.8T）。extract_metrics 现读 passed=42、无 missing/BAD 行；消融 `e1_medium/ablation/no_trusted_sharing_protection` check_case OK；e3_as05 七方法数字与 3.6/8.4 表一致（locality 40277 / sha `b324d083a416`）。双跑/followup/smoke 进程均不存在，**按 12-10 拍板继续延后，交导师后再挂**。无异常，无动作。
- **12-11 01:15 UTC 巡检（独立复核收尾）**：与 00:45 收尾盘点结论一致——日志 `2026-12-11_00:40:57 REPAIR QUEUE DONE missing=0`，FAILED/GAVE UP/signal 计 0；pgrep 无队列本体、ps 无 runner 残留；磁盘 15%。本轮重新逐格跑 `check_case.py`：42/42 全 OK + 消融 `e1_medium/ablation/no_trusted_sharing_protection` OK；extract_metrics 现读 passed=42 missing=0。双跑/followup 进程均不存在（pgrep 空），smoke 已收尾（`~/ccf-followup-20261210/` 仅 window_03 产物），**按 12-10 拍板继续延后，交导师后再挂**。盘点表已写入 8.4。无修复动作。
- **12-11 00:45 UTC 巡检（收尾盘点）**：补跑队列已正常退出——日志 `2026-12-11_00:40:57 REPAIR QUEUE DONE missing=0`，REPAIRED 计 6（全 attempt 1），FAILED/GAVE UP/signal 计 0；pgrep 无 queue_repair_par.sh 本体（仅匹配巡检自身命令串）、无 runner 残留（ps 空）；磁盘 15%。**独立逐格复核**：42 格 `check_case.py` 全 OK + 消融 OK（消融真实路径 `e1_medium/ablation/no_trusted_sharing_protection`，巡检首次用猜测路径 `.../ablation/window_00/...` 报 BAD 系路径错，非数据问题）；extract_metrics 现读 e3_as05 七方法全 passed，数字与 3.6 表一致（locality 40277 / sha `b324d083a416` / 1261.3 min）。双跑/followup/smoke 进程均不存在，**按 12-10 拍板继续延后，交导师后再挂**。e3 表已写入论文 6.10 + Table 12（见 3.6）。无修复动作。
- **12-11 00:15 巡检**（服务器时间 UTC）：补跑队列存活（PID 4026260，worker 子壳 663202，ps 核实 runner PPID=663202/PGID=4026260；4026259 为启动包装壳）；剩 1 runner 在跑（e3_as05/secure_locality PID 663207 已跑 20h36m，R 态 CPU≈99.9%，CPU 时间 20:35:47≈墙钟 20:35:49）；进度 **41/42**（extract_metrics 现读 passed=41 missing=1，缺格仅 e3_as05/secure_locality）；磁盘 15%；补跑日志 REPAIRED 计 5（全 attempt 1）、FAILED/GAVE UP/signal/DONE 计 0。双跑/followup/smoke 进程均不存在（pgrep 空，符合 12-10 延后安排）。参考：同波次 FusedReplay 格实测 1284–1469 min，预计 12-11 01:00–04:10 UTC 收尾。无动作。
- **12-10 23:45 巡检**（服务器时间 UTC）：补跑队列存活（PID 4026260，worker 子壳 663202，ps 核实 runner PPID=663202/PGID=4026260；4026259 为启动包装壳）；剩 1 runner 在跑（e3_as05/secure_locality PID 663207 已跑 20h06m，R 态 CPU≈99.9%，CPU 时间 20:05:54≈墙钟 20:05:56）；进度 **41/42**（extract_metrics 现读 passed=41 missing=1，缺格仅 e3_as05/secure_locality）；磁盘 15%；补跑日志 REPAIRED 计 5（全 attempt 1）、FAILED/GAVE UP/signal/DONE 计 0。双跑/followup/smoke 进程均不存在（pgrep 空，符合 12-10 延后安排）。参考：同波次 FusedReplay 格实测 1284–1469 min，预计 12-11 01:00–04:10 UTC 收尾。无动作。
- **12-10 23:15 巡检**（服务器时间 UTC）：补跑队列存活（PID 4026260，worker 子壳 663202，ps 核实 runner PPID=663202/PGID=4026260；4026259 为启动包装壳）；剩 1 runner 在跑（e3_as05/secure_locality PID 663207 已跑 19h36m，R 态 CPU≈99.9%，CPU 时间 19:35:48≈墙钟 19:35:50）；进度 **41/42**（extract_metrics 现读 passed=41 missing=1，缺格仅 e3_as05/secure_locality）；磁盘 15%；补跑日志 REPAIRED 计 5（全 attempt 1）、FAILED/GAVE UP/signal/DONE 计 0。双跑/followup/smoke 进程均不存在（pgrep 仅匹配巡检自身命令串，符合 12-10 延后安排）。参考：同波次 FusedReplay 格实测 1284–1469 min，预计 12-11 01:00–04:10 UTC 收尾。无动作。
- **12-10 22:45 巡检**（服务器时间 UTC）：补跑队列存活（PID 4026260，worker 子壳 663202，ps 核实 runner PPID=663202/PGID=4026260；4026259 为启动包装壳）；剩 1 runner 在跑（e3_as05/secure_locality PID 663207 已跑 19h06m，R 态 CPU≈99.9%，CPU 时间 19:05:48≈墙钟 19:05:50）；进度 **41/42**（extract_metrics 现读 passed=41 missing=1，缺格仅 e3_as05/secure_locality）；磁盘 15%；补跑日志 REPAIRED 计 5（全 attempt 1）、FAILED/GAVE UP/signal/DONE 计 0。双跑/followup/smoke 进程均不存在（pgrep 仅匹配巡检自身命令串，符合 12-10 延后安排）。参考：同波次 FusedReplay 格实测 1284–1469 min，预计 12-11 01:00–04:10 UTC 收尾。无动作。
- **12-10 22:15 巡检**（服务器时间 UTC）：补跑队列存活（PID 4026260，worker 子壳 663202，ps 核实 runner PPID=663202/PGID=4026260；4026259 为启动包装壳）；剩 1 runner 在跑（e3_as05/secure_locality PID 663207 已跑 18h36m，R 态 CPU≈99.9%，CPU 时间 18:35:49≈墙钟 18:35:50）；进度 **41/42**（extract_metrics 现读 passed=41 missing=1，缺格仅 e3_as05/secure_locality）；磁盘 15%；补跑日志 REPAIRED 明细逐行核实共 **5** 条（e1_medium/locality + e3 四格，全 attempt 1；上一条 21:47 记"计 6"系误计，特此更正）、FAILED/GAVE UP/signal 计 0、REPAIR QUEUE DONE 尚未出现。双跑/followup/smoke 进程均不存在（pgrep 仅匹配巡检自身命令串，符合 12-10 延后安排）。参考：同波次 FusedReplay 格实测 1284–1469 min，预计 12-11 01:00–04:10 UTC 收尾。无动作。
- **12-10 21:47 巡检**（服务器时间 UTC）：补跑队列存活（PID 4026260，worker 子壳 663202，ps 核实 PPID=4026260 非第二队列；4026259 为启动包装壳）；剩 1 runner 在跑（e3_as05/secure_locality PID 663207 已跑 18h06m，CPU≈99.9%，CPU 时间 18:06:17≈墙钟 18:06:19）；进度 **41/42**（extract_metrics 现读 passed=41 missing=1，缺格仅 e3_as05/secure_locality）；磁盘 15%；补跑日志 REPAIRED 计 6（含 e1_medium/secure_locality，全 attempt 1）、FAILED/GAVE UP/signal 计 0、REPAIR QUEUE DONE 尚未出现。双跑/followup/smoke 进程均不存在（pgrep 空，符合 12-10 延后安排）。参考：同波次 FusedReplay 格实测 1284–1469 min，预计 12-11 01:00–04:10 UTC 收尾。无动作。
- **12-10 21:15 巡检**（服务器时间 UTC）：补跑队列存活（PID 4026260，worker 子壳 663202，ps 核实 PPID=4026260 非第二队列；4026259 为启动包装壳）；剩 1 runner 在跑（e3_as05/secure_locality PID 663207 已跑 17h36m，R 态 CPU≈99.9%，CPU 时间 17:36:32≈墙钟 17:36:33）；进度 **41/42**（extract_metrics 现读 passed=41 missing=1，缺格仅 e3_as05/secure_locality）；磁盘 15%；补跑日志 REPAIRED 计 5（全 attempt 1）、FAILED/GAVE UP/signal 计 0、REPAIR QUEUE DONE 尚未出现。双跑/followup/smoke 进程均不存在（pgrep 空，符合 12-10 延后安排）。参考：同波次 FusedReplay 格实测 1284–1469 min，预计 12-11 01:00–04:10 UTC 收尾。无动作。
- **12-10 20:45 巡检**（服务器时间 UTC）：补跑队列存活（PID 4026260，worker 子壳 663202；4026259 为启动包装壳）；剩 1 runner 在跑（e3_as05/secure_locality PID 663207 已跑 17h06m，R 态 CPU≈99.9%，CPU 时间 17:05:53≈墙钟 17:05:55）；进度 **41/42**（extract_metrics 现读 passed=41 missing=1，缺格仅 e3_as05/secure_locality）；磁盘 15%；补跑日志 REPAIRED 计 5（全 attempt 1）、FAILED/GAVE UP/signal/DONE 计 0。双跑/followup/smoke 进程均不存在（pgrep 空，符合 12-10 延后安排）。参考：同波次 FusedReplay 格实测 1284–1469 min，预计 12-11 01:00–04:10 UTC 收尾。无动作。
- **12-10 20:15 巡检**（服务器时间 UTC）：补跑队列存活（PID 4026260，worker 子壳 663202；4026259 为启动包装壳）；剩 1 runner 在跑（e3_as05/secure_locality PID 663207 已跑 16h36m，CPU≈99.9%，CPU 时间 16:35:51≈墙钟 16:35:53）；进度 **41/42**（extract_metrics 现读 passed=41 missing=1，缺格仅 e3_as05/secure_locality）；磁盘 15%；补跑日志 REPAIRED 计 5（全 attempt 1）、FAILED/GAVE UP/signal/DONE 计 0。双跑/followup/smoke 进程均不存在（pgrep 空，符合 12-10 延后安排）。参考：同波次 FusedReplay 格实测 1284–1469 min，预计 12-11 01:00–04:10 UTC 收尾。无动作。
- **12-10 19:45 巡检**（服务器时间 UTC）：补跑队列存活（PID 4026260，worker 子壳 663202，ps 核实 runner PPID=663202/PGID=4026260；4026259 为启动包装壳）；剩 1 runner 在跑（e3_as05/secure_locality PID 663207 已跑 16h06m，R 态 CPU≈99.9%，CPU 时间 16:05:52≈墙钟 16:05:54）；进度 **41/42**（extract_metrics 现读 passed=41 missing=1，缺格仅 e3_as05/secure_locality）；磁盘 15%；补跑日志 REPAIRED 计 5（全 attempt 1）、FAILED/GAVE UP/signal/DONE 计 0。双跑/followup/smoke 进程均不存在（pgrep 空，符合 12-10 延后安排）。参考：同波次 FusedReplay 格实测 1284–1469 min，预计 12-11 01:00–04:10 UTC 收尾。无动作。
- **12-10 19:15 巡检**（服务器时间 UTC）：补跑队列存活（PID 4026260，worker 子壳 663202，ps 核实 runner PPID=663202/PGID=4026260；pgrep 另见 4026259 为启动包装壳、4026260 之父，非第二队列）；剩 1 runner 在跑（e3_as05/secure_locality PID 663207 已跑 15h36m，R 态 CPU≈99.9%，CPU 时间 15:35:50≈墙钟 15:35:51）；进度 **41/42**（extract_metrics 现读 passed=41 missing=1，缺格仅 e3_as05/secure_locality）；磁盘 15%；补跑日志 REPAIRED 计 5（全 attempt 1）、FAILED/GAVE UP/signal/DONE 计 0。双跑/followup/smoke 队列进程均不存在（pgrep 仅匹配巡检自身命令串，符合 12-10 延后安排）。参考：同波次 FusedReplay 格实测 1284–1469 min，预计 12-11 01:00–04:10 UTC 收尾。无动作。
- **12-10 18:45 巡检**（服务器时间 UTC）：补跑队列存活（PID 4026260，worker 子壳 663202，ps 核实 runner PPID=663202/PGID=4026260）；剩 1 runner 在跑（e3_as05/secure_locality PID 663207 已跑 15h05m，R 态 CPU≈99.9%，CPU 时间 15:05:49≈墙钟 15:05:50）；进度 **41/42**（extract_metrics 现读 passed=41 missing=1，缺格仅 e3_as05/secure_locality）；磁盘 15%；补跑日志 REPAIRED 计 5（全 attempt 1）、FAILED/GAVE UP/signal/DONE 计 0。双跑/followup/smoke 队列进程均不存在（pgrep 空，符合 12-10 延后安排）。参考：同波次 FusedReplay 格实测 1284–1469 min，预计 12-11 01:00–04:10 UTC 收尾。无动作。
- **12-10 18:15 巡检**（服务器时间 UTC）：补跑队列存活（PID 4026260，worker 子壳 663202，ps 核实 PPID 非第二队列）；剩 1 runner 在跑（e3_as05/secure_locality PID 663207 已跑 14h36m，CPU 时间 14:35:51≈墙钟 14:35:52）；进度 **41/42**（extract_metrics 现读 passed=41 missing=1，缺格仅 e3_as05/secure_locality）；磁盘 15%；补跑日志 REPAIRED 计 5（全 attempt 1）、FAILED/GAVE UP/signal/DONE 计 0。双跑/followup/smoke 队列进程均不存在（pgrep 空，符合 12-10 延后安排）。参考：同波次 FusedReplay 格实测 1284–1469 min，预计 12-11 01:00–04:10 UTC 收尾。无动作。
- **12-10 17:45 巡检**（服务器时间 UTC）：补跑队列存活（PID 4026260，worker 子壳 663202）；剩 1 runner 在跑（e3_as05/secure_locality PID 663207 已跑 14h06m，R 态，CPU 时间 14:05:49≈墙钟 14:05:51）；进度 **41/42**（extract_metrics 现读 passed=41 missing=1，缺格仅 e3_as05/secure_locality）；磁盘 15%；补跑日志 REPAIRED 计 5（全 attempt 1）、FAILED/GAVE UP/signal/DONE 计 0。双跑/followup/smoke 队列进程均不存在（符合 12-10 延后安排）。无动作。
- **12-10 17:15 巡检**（服务器时间 UTC）：补跑队列存活（PID 4026260，worker 子壳 663202）；剩 1 runner 在跑（e3_as05/secure_locality PID 663207 已跑 13h36m，R 态，CPU 时间 13:35:50≈墙钟 13:35:51）；进度 **41/42**（extract_metrics 现读 passed=41 missing=1，缺格仅 e3_as05/secure_locality）；磁盘 15%；补跑日志 REPAIRED 计 5（全 attempt 1）、FAILED/GAVE UP/signal/DONE 计 0。双跑/followup/smoke 队列进程均不存在（pgrep 空，符合 12-10 延后安排）。参考：同波次 FusedReplay 格实测 1284–1469 min，预计 12-11 01:00–04:10 UTC 收尾。无动作。
- **12-10 16:45 巡检**（服务器时间 UTC）：补跑队列存活（PID 4026260，worker 子壳 663202）；剩 1 runner 在跑（e3_as05/secure_locality PID 663207 已跑 13h06m，R 态 CPU≈99.9%，CPU 时间 13:05:47≈墙钟 13:05:49）；进度 **41/42**（extract_metrics 现读 passed=41 missing=1，缺格仅 e3_as05/secure_locality）；磁盘 15%；补跑日志 REPAIRED 计 5（全 attempt 1）、FAILED/GAVE UP/signal/DONE 计 0。双跑/followup/smoke 队列进程均不存在（符合 12-10 延后安排）。参考：同波次 FusedReplay 格实测 1284–1469 min，预计 12-11 01:00–04:10 UTC 收尾。无动作。
- **12-10 16:15 巡检**（服务器时间 UTC）：补跑队列存活（PID 4026260，worker 子壳 663202）；剩 1 runner 在跑（e3_as05/secure_locality PID 663207 已跑 12h36m，R 态 CPU≈99.9%，CPU 时间 12:35:49≈墙钟 12:35:50）；进度 **41/42**（extract_metrics 现读 passed=41 missing=1，缺格仅 e3_as05/secure_locality）；磁盘 15%；补跑日志 REPAIRED 计 5（全 attempt 1）、FAILED/GAVE UP/signal/DONE 计 0。双跑/followup/smoke 队列进程均不存在（符合 12-10 延后安排）。参考：同波次 FusedReplay 格实测 1284–1469 min，预计 12-11 01:00–04:10 UTC 收尾。无动作。
- **12-10 15:45 巡检**（服务器时间 UTC）：补跑队列存活（PID 4026260，worker 子壳 663202）；剩 1 runner 在跑（e3_as05/secure_locality PID 663207 已跑 12h06m，CPU 时间 12:05:45≈墙钟 12:05:46）；进度 **41/42**（extract_metrics 现读 passed=41 missing=1，缺格仅 e3_as05/secure_locality）；磁盘 15%；补跑日志 REPAIRED 计 5（全 attempt 1）、FAILED/GAVE UP/signal/DONE 计 0。双跑/followup/smoke 队列进程均不存在（符合 12-10 延后安排）。**次要清理**：发现两个前会话残留的 smoke 等待循环（PID 3206097/3213424，`while pgrep -f failure_smoke.py` 互相匹配永不退出；failure_smoke.py 本体已确认不在），已按 PID kill 并核实退出，未动任何队列。参考：同波次 FusedReplay 格实测 1284–1469 min，预计 12-11 01:00–04:10 UTC 收尾。
- **12-10 15:15 巡检**（服务器时间 UTC）：补跑队列存活（PID 4026260，worker 子壳 663202）；剩 1 runner 在跑（e3_as05/secure_locality PID 663207 已跑 11h36m，R 态 CPU≈99.9%，CPU 时间 11:35:52=墙钟 11:35:53）；进度 **41/42**（extract_metrics 现读 passed=41 missing=1，缺格仅 e3_as05/secure_locality）；磁盘 15%；补跑日志 REPAIRED 计 5（全 attempt 1）、FAILED/GAVE UP/signal/DONE 计 0。双跑/followup/smoke 进程均不存在（符合 12-10 延后安排）。参考：同波次 FusedReplay 格实测 1284–1469 min，预计 12-11 01:00–04:10 UTC 收尾。无动作。
- **12-10 14:45 巡检**（服务器时间 UTC）：补跑队列存活（PID 4026260，worker 子壳 663202，ps 核实 PPID/PGID 非第二队列）；剩 1 runner 在跑（e3_as05/secure_locality PID 663207 已跑 11h06m，CPU≈99.9%，CPU 时间 11:06:13=墙钟 11:06:14）；进度 **41/42**（extract_metrics 现读 passed=41 missing=1，缺格仅 e3_as05/secure_locality）；磁盘 15%；补跑日志 REPAIRED 计 5（全 attempt 1）、FAILED/GAVE UP/signal/DONE 计 0。双跑/followup/smoke 进程均不存在（符合 12-10 延后安排）。参考：同波次 FusedReplay 格实测 1284–1469 min，预计 12-11 01:00–04:10 UTC 收尾。无动作。
- **12-10 14:15 巡检**（服务器时间 UTC）：补跑队列存活（PID 4026260，worker 子壳 663202）；剩 1 runner 在跑（e3_as05/secure_locality PID 663207 已跑 10h36m，R 态 CPU≈99.9%，CPU 时间=墙钟）；进度 **41/42**（extract_metrics 现读 passed=41 missing=1，缺格仅 e3_as05/secure_locality）；磁盘 15%；补跑日志 REPAIRED 计 5（全 attempt 1）、FAILED/GAVE UP/signal/DONE 计 0。双跑/followup/smoke 进程均不存在（pgrep 空，符合 12-10 延后安排）。无动作。
- **12-10 13:45 巡检**（服务器时间 UTC）：补跑队列存活（PID 4026260，worker 子壳 663202）；剩 1 runner 在跑（e3_as05/secure_locality PID 663207 已跑 10h06m，R 态 CPU≈99.9%，CPU 时间=墙钟）；进度 **41/42**（extract_metrics 现读 passed=41 missing=1，缺格仅 e3_as05/secure_locality）；磁盘 15%；补跑日志 REPAIRED 计 5（全 attempt 1）、FAILED/GAVE UP/signal/DONE 计 0。双跑/followup/smoke 进程均不存在（pgrep 仅匹配巡检自身命令串，符合 12-10 延后安排）。无动作。
- **12-10 13:15 巡检**（服务器时间 UTC）：补跑队列存活（PID 4026260，worker 子壳 663202）；剩 1 runner 在跑（e3_as05/secure_locality PID 663207 已跑 9h36m，R 态 CPU≈99.9%，CPU 时间=墙钟）；进度 **41/42**（extract_metrics 现读 passed=41 missing=1，缺格仅 e3_as05/secure_locality）；磁盘 15%；补跑日志 REPAIRED 计 5（全 attempt 1）、FAILED/GAVE UP/signal/DONE 计 0。双跑/followup/smoke 进程均不存在（pgrep 仅匹配巡检自身命令串，符合 12-10 延后安排）。无动作。
- **12-10 12:45 巡检**（服务器时间 UTC）：补跑队列存活（PID 4026260，worker 子壳 663202）；剩 1 runner 在跑（e3_as05/secure_locality PID 663207 已跑 9h06m，R 态 CPU≈99.9%，CPU 时间=墙钟）；进度 **41/42**（extract_metrics 现读 passed=41 missing=1，缺格仅 e3_as05/secure_locality）；磁盘 15%；补跑日志 REPAIRED 计 5（全 attempt 1）、FAILED/GAVE UP/signal/DONE 计 0。双跑/followup/smoke 进程均不存在（pgrep 空，符合 12-10 延后安排）。无动作。
- **12-10 12:15 巡检**（服务器时间 UTC）：补跑队列存活（PID 4026260，worker 子壳 663202）；剩 1 runner 在跑（e3_as05/secure_locality PID 663207 已跑 8h36m，R 态 CPU≈99.9%，CPU 时间=墙钟）；进度 **41/42**（extract_metrics 现读 passed=41 missing=1，缺格仅 e3_as05/secure_locality）；磁盘 15%；补跑日志 REPAIRED 计 5（全 attempt 1）、FAILED/GAVE UP/signal/DONE 计 0。双跑/followup/smoke 进程均不存在（pgrep 空，符合 12-10 延后安排）。无动作。
- **12-10 11:45 巡检**（服务器时间 UTC）：补跑队列存活（PID 4026260，worker 子壳 663202）；剩 1 runner 在跑（e3_as05/secure_locality PID 663207 已跑 8h06m，R 态 CPU≈99.9%，CPU 时间=墙钟）；进度 **41/42**（extract_metrics 现读 passed=41 missing=1，缺格仅 e3_as05/secure_locality）；磁盘 15%；补跑日志 REPAIRED 计 5（全 attempt 1）、FAILED/GAVE UP/signal/DONE 计 0。双跑/followup/smoke 进程均不存在（pgrep 空，符合 12-10 延后安排）。无动作。
- **12-10 11:15 巡检**（服务器时间 UTC）：补跑队列存活（PID 4026260，worker 子壳 663202）；剩 1 runner 在跑（e3_as05/secure_locality PID 663207 已跑 7h36m，R 态 CPU≈99.9%，CPU 时间=墙钟）；进度 **41/42**（extract_metrics 现读 passed=41 missing=1，缺格仅 e3_as05/secure_locality）；磁盘 15%；补跑日志 REPAIRED 计 5（全 attempt 1）、FAILED/GAVE UP/signal/DONE 计 0。双跑/followup/smoke 进程均不存在（pgrep 仅匹配到巡检自身命令串，符合 12-10 延后安排）。无动作。
- **12-10 10:45 巡检**（服务器时间 UTC）：补跑队列存活（PID 4026260，worker 子壳 663202）；剩 1 runner 在跑（e3_as05/secure_locality PID 663207 已跑 7h06m，R 态 CPU≈99.9%，CPU 时间=墙钟）；进度 **41/42**（extract_metrics 现读 passed=41 missing=1，缺格仅 e3_as05/secure_locality）；磁盘 15%；补跑日志 REPAIRED 计 5（全 attempt 1）、FAILED/GAVE UP/signal/DONE 计 0。双跑/followup/smoke 进程均不存在（pgrep 仅匹配到巡检自身命令串，符合 12-10 延后安排）。无动作。
- **12-10 10:15 巡检**（服务器时间 UTC）：补跑队列存活（PID 4026260，worker 子壳 663202）；剩 1 runner 在跑（e3_as05/secure_locality PID 663207 已跑 6h36m，R 态 CPU≈99.9%，CPU 时间=墙钟）；进度 **41/42**（extract_metrics 现读 passed=41 missing=1，缺格仅 e3_as05/secure_locality）；磁盘 15%；补跑日志 REPAIRED 计 5（全 attempt 1）、FAILED/GAVE UP/signal/DONE 计 0。双跑/followup/smoke 进程均不存在（pgrep 仅匹配到巡检自身命令串，符合 12-10 延后安排）。无动作。
- **12-10 08:58 巡检**（服务器时间 UTC）：补跑队列存活（PID 4026260，worker 子壳 663202，ps 核实 PPID）；剩 1 runner 在跑（e3_as05/secure_locality PID 663207 已跑 5h19m，R 态 CPU≈99.9%，CPU 时间=墙钟）；进度 **41/42**（extract_metrics 现读 passed=41 missing=1，缺格仅 e3_as05/secure_locality）；双跑队列存活（PID 4124838，闸门等待 PID 4026260，日志仅 waiting 行）；磁盘 15%；补跑日志 REPAIRED 计 5（全 attempt 1）、FAILED/GAVE UP/signal/DONE 计 0，双跑日志 PASS/DIFF/GAVE UP/DONE 计 0。无动作。
- **12-10 08:28 巡检**（服务器时间 UTC）：补跑队列存活（PID 4026260，worker 子壳 663202，ps 核实 PPID 非第二队列）；剩 1 runner 在跑（e3_as05/secure_locality PID 663207 已跑 4h49m）；进度 **41/42**（extract_metrics 现读 passed=41 missing=1，缺格仅 e3_as05/secure_locality）；双跑队列存活（PID 4124838，闸门等待 PID 4026260，日志仅 waiting 行）；磁盘 15%；补跑日志 REPAIRED 计 5（全 attempt 1）、FAILED/GAVE UP/signal/DONE 计 0，双跑日志 PASS/DIFF/GAVE UP/DONE 计 0。无动作。
- **12-10 07:58 巡检**（服务器时间）：补跑队列存活（PID 4026260，worker 子壳 663202）；剩 1 runner 在跑（e3_as05/secure_locality PID 663207 已跑 4h19m，R 态 CPU≈99.9%，CPU 时间≈墙钟）；进度 **41/42**（extract_metrics 现读 passed=41 missing=1，缺格仅 e3_as05/secure_locality）；双跑队列存活（PID 4124838，闸门等待 PID 4026260，日志仅 waiting 行）；磁盘 15%；补跑日志 REPAIRED 计 5、FAILED/GAVE UP/signal/DONE 计 0，双跑日志 PASS/DIFF/GAVE UP/DONE 计 0。无动作。
- **12-10 06:58 巡检**（服务器时间）：补跑队列存活（PID 4026260，worker 子壳 663202）；**e3_as05/ours 06:44 REPAIRED（attempt 1，1468.8 min，sha `0b9897245b9a`）**，剩 1 runner 在跑（e3_as05/secure_locality 已跑 3h19m，R 态 CPU≈100%，CPU 时间≈墙钟）；进度 **41/42**（extract_metrics 现读 passed=41 missing=1，缺格仅 e3_as05/secure_locality）；双跑队列存活（PID 4124838，闸门等待 PID 4026260，日志仅 waiting 行）；磁盘 15%；补跑日志 REPAIRED 计 5、FAILED/GAVE UP/signal/DONE 计 0，双跑日志 PASS/DIFF/GAVE UP/DONE 计 0。无动作。
- **12-10 06:28 巡检**（服务器时间）：补跑队列存活（PID 4026260，worker 子壳 663202/4026322）；剩 2 runner 在跑（e3_as05/ours 已跑 24h13m、secure_locality 2h49m，均 R 态 CPU≈100%，CPU 时间≈墙钟）；进度 **40/42**（extract_metrics 现读 passed=40 missing=2，缺格 ours/secure_locality 全在 e3_as05）；双跑队列存活（PID 4124838，闸门等待 PID 4026260，日志仅 waiting 行）；磁盘 15%；补跑日志 REPAIRED 计 4、FAILED/GAVE UP/signal/DONE 计 0，双跑日志 PASS/DIFF/GAVE UP/DONE 计 0。无动作。
- **12-10 05:58 巡检**（服务器时间）：补跑队列存活（PID 4026260，worker 子壳 663202/4026322）；剩 2 runner 在跑（e3_as05/ours 已跑 23h43m、secure_locality 2h19m，均 R 态 CPU≈100%，CPU 时间≈墙钟）；进度 **40/42**（extract_metrics 现读 passed=40 missing=2，缺格 ours/secure_locality 全在 e3_as05）；双跑队列存活（PID 4124838，闸门等待 PID 4026260，日志仅 waiting 行）；磁盘 15%；补跑日志 REPAIRED 计 4、FAILED/GAVE UP/signal/DONE 计 0，双跑日志 PASS/DIFF/GAVE UP/DONE 计 0。无动作。
- **12-10 05:29 巡检**（服务器时间）：补跑队列存活（PID 4026260，worker 子壳 663202/4026322）；**e3_as05/secure_first_fit 05:12、secure_random_fit 05:24 REPAIRED（均 attempt 1）**，剩 2 runner 在跑（ours 已跑 23h13m、secure_locality 1h49m，均 R 态 CPU≈100%）；进度 **40/42**（extract_metrics 现读 passed=40 missing=2，缺格 ours/secure_locality 全在 e3_as05）；双跑队列存活（PID 4124838，闸门等待 PID 4026260，日志仅 waiting 行）；磁盘 15%；补跑日志 REPAIRED 计 4、FAILED/GAVE UP/signal/DONE 计 0，双跑日志 PASS/DIFF/GAVE UP/DONE 计 0。无动作。

- **12-10 04:59 巡检**（服务器时间）：补跑队列存活（PID 4026260，663202 等为其 worker 子进程，ps 核实 PPID），4 runner 在跑 e3_as05（ours/secure_first_fit 已跑 22h43m，secure_random_fit 21h51m，secure_locality 1h19m）；进度 **38/42**（extract_metrics 现读 passed=38 missing=4，缺格 ours/secure_first_fit/secure_random_fit/secure_locality 全在 e3_as05）；双跑队列存活（PID 4124838，闸门等待 PID 4026260，日志仅 waiting 行）；磁盘 15%；补跑日志 grep FAILED/GAVE UP/signal/DONE 计数 0，双跑日志 grep DIFF/GAVE UP/DONE 计数 0。注：ours/ff 耗时已超 secure_load 实测 21.4h，档案 3.6 已注明 as=0.5 真实耗时未知，不算异常。无动作。
- **12-10 04:28 巡检**（服务器时间）：补跑队列存活（PID 4026260），4 runner 在跑 e3_as05（ours/secure_first_fit 已跑 22h13m，secure_random_fit 21h21m，secure_locality 49m——03:39 起，均 R 态 CPU≈100%）；进度 **38/42**（extract_metrics 现读 passed=38 missing=4，缺格 ours/secure_first_fit/secure_random_fit/secure_locality 全在 e3_as05）；双跑队列存活（PID 4124838，闸门等待中，日志仅 waiting 行）；磁盘 15%；补跑日志 grep FAILED/GAVE UP/signal 计数 0，双跑日志 grep PASS/DIFF/GAVE UP/DONE 计数 0。核查项：pgrep 出现第二个 queue_repair_par.sh PID 663202，ps 核实其 PPID=4026260，是 secure_load 完成后接棒 secure_locality 的 worker 子进程，非重复队列；并行会话的 medium/secure_first_fit runner（652171）已退出（结果已记入第 4 节）。无动作。
- **12-10 03:58 巡检**（服务器时间）：补跑队列存活（PID 4026260），4 runner 在跑 e3_as05（ours/secure_first_fit 已跑 21h43m，secure_random_fit 20h51m，secure_locality 19m——03:39 起，均 R 态 CPU≈100%）；**e3_as05/secure_load 03:39 REPAIRED（attempt 1，1284.0 min）**，进度 **38/42**（extract_metrics 现读 passed=38 missing=4，缺格 ours/secure_first_fit/secure_random_fit/secure_locality 全在 e3_as05）；双跑队列存活（PID 4124838，闸门等待中，日志仅 waiting 行）；磁盘 15%；补跑日志 grep FAILED/GAVE UP/signal 计数 0，双跑日志 grep PASS/DIFF/GAVE UP/DONE 计数 0。并行会话的第 5 个 runner（PID 652171，medium/secure_first_fit，独立树）仍在跑（36m），未动。无动作。
- **12-10 03:28 巡检**（服务器时间）：补跑队列存活（PID 4026260），4 runner 在跑 e3_as05（ours/secure_load/secure_first_fit 已跑 21h13m，secure_random_fit 20h21m；ps 核实均 R 态、CPU≈100%、CPU 时间≈墙钟），secure_locality 排队；双跑队列存活（PID 4124838，闸门等待中，日志仅 waiting 行）；进度 **37/42**（extract_metrics 现读 passed=37 missing=5，缺格全在 e3_as05）；磁盘 15%；补跑日志 grep FAILED/GAVE UP/signal 计数 0，双跑日志 grep PASS/DIFF/GAVE UP/DONE 计数 0。**次要观察**：03:22 起出现第 5 个 runner（PID 652171，secure_first_fit，medium，输出独立树 `~/ccf-verify-medium-ff/`），父进程是独立 nohup bash、不属于本两队列——应为并行会话的 medium 复核任务，不覆盖任何已有结果，未动，仅记录。无其他动作。
- **12-10 02:59 巡检**（服务器时间）：补跑队列存活（PID 4026260），4 runner 在跑 e3_as05（ours/secure_load/secure_first_fit 已跑 20h43m，secure_random_fit 19h51m；ps 核实四者均 R 态、CPU≈100%、CPU 时间≈墙钟，非卡死），secure_locality 排队；双跑队列存活（PID 4124838，闸门等待中，日志仅 waiting 行）；进度 **37/42**（extract_metrics 现读 passed=37 missing=5，缺格全在 e3_as05）；磁盘 15%；补跑日志 grep FAILED/GAVE UP/signal 计数 0，双跑日志 grep PASS/DIFF/GAVE UP/DONE 计数 0。无动作。
- **12-10 02:28 巡检**（服务器时间）：补跑队列存活（PID 4026260），4 runner 在跑 e3_as05（ours/secure_load/secure_first_fit 已跑 20h13m，secure_random_fit 19h21m），secure_locality 排队；双跑队列存活（PID 4124838，闸门等待中，日志仅 waiting 行）；进度 **37/42**（extract_metrics 现读 passed=37 missing=5，缺格全在 e3_as05）；磁盘 15%；补跑日志 grep FAILED/GAVE UP/signal 计数 0，双跑日志 grep PASS/DIFF/GAVE UP/DONE 计数 0。无动作。
- **12-10 01:58 巡检**（服务器时间）：补跑队列存活（PID 4026260），4 runner 在跑 e3_as05（ours/secure_load/secure_first_fit 已跑 19h43m，secure_random_fit 18h51m），secure_locality 排队；双跑队列存活（PID 4124838，闸门等待中，日志仅 waiting 行）；进度 **37/42**（extract_metrics 现读 passed=37 missing=5，缺格全在 e3_as05）；磁盘 15%；补跑日志 grep FAILED/GAVE UP/signal 计数 0，双跑日志 grep PASS/DIFF/GAVE UP/DONE 计数 0。无动作。
- **12-10 01:28 巡检**（服务器时间）：补跑队列存活（PID 4026260），4 runner 在跑 e3_as05（ours/secure_load/secure_first_fit 已跑 19h13m，secure_random_fit 18h21m），secure_locality 排队；双跑队列存活（PID 4124838，闸门等待中，日志仅 waiting 行）；进度 **37/42**（extract_metrics 现读 passed=37 missing=5，缺格全在 e3_as05）；磁盘 15%；补跑日志 grep FAILED/GAVE UP/signal 计数 0，双跑日志 grep PASS/DIFF/GAVE UP/DONE 计数 0。无动作。
- **12-10 00:58 巡检**（服务器时间）：补跑队列存活（PID 4026260），4 runner 在跑 e3_as05（ours/secure_load/secure_first_fit 已跑 18h43m，secure_random_fit 17h51m），secure_locality 排队；双跑队列存活（PID 4124838，闸门等待中，日志仅 waiting 行）；进度 **37/42**（extract_metrics 现读 passed=37 missing=5，缺格全在 e3_as05）；磁盘 15%；补跑日志 grep FAILED/GAVE UP/signal 计数 0，双跑日志 grep PASS/DIFF/GAVE UP/DONE 计数 0。无动作。
- **12-10 00:28 巡检**（服务器时间）：补跑队列存活（PID 4026260），4 runner 在跑 e3_as05（ours/secure_load/secure_first_fit 已跑 18h13m，secure_random_fit 17h21m），secure_locality 排队；双跑队列存活（PID 4124838，闸门等待中，日志仅 waiting 行）；进度 **37/42**（extract_metrics 现读 passed=37 missing=5，缺格全在 e3_as05）；磁盘 15%；补跑日志 grep FAILED/GAVE UP/signal 计数 0，双跑日志 grep PASS/DIFF/GAVE UP/DONE 计数 0。无动作。
- **12-10 07:28 巡检**（服务器时间 UTC）：补跑队列存活（PID 4026260），4 格已 REPAIRED（secure_load 03:39 / secure_first_fit 05:12 / secure_random_fit 05:24 / ours 06:44，全部 attempt 1，ours 耗时 1468.8 min）；最后 1 格 e3_as05/secure_locality 在跑（03:39 起，已 3h49m；pgrep 看到的 663202 是 4026260 的作业子 shell，pstree 核实非第二队列）；双跑队列存活（PID 4124838，闸门等待中，日志仅 waiting 行）；进度 **41/42**（extract_metrics 现读 passed=41 missing=1）；磁盘 15%；补跑日志 grep FAILED/GAVE UP/signal 计数 0，双跑日志 grep PASS/DIFF/GAVE UP/DONE 计数 0。次要记录：巡检行在 12-09 23:58 后至本次有约 7.5h 空档（原因未查，队列侧无损失）。无动作。
- **23:58 巡检**（服务器时间）：补跑队列存活（PID 4026260），4 runner 在跑 e3_as05（ours/secure_load/secure_first_fit 已跑 17h43m，secure_random_fit 16h51m），secure_locality 排队；双跑队列存活（PID 4124838，闸门等待中，日志仅 waiting 行）；进度 **37/42**（extract_metrics 现读 passed=37 missing=5，缺格全在 e3_as05）；磁盘 15%；补跑日志 grep FAILED/GAVE UP/signal 计数 0，双跑日志 grep PASS/DIFF/GAVE UP/DONE 计数 0。无动作。
- **23:28 巡检**（服务器时间）：补跑队列存活（PID 4026260），4 runner 在跑 e3_as05（ours/secure_load/secure_first_fit 已跑 17h13m，secure_random_fit 16h21m），secure_locality 排队；双跑队列存活（PID 4124838，闸门等待中，日志仅 waiting 行）；进度 **37/42**（extract_metrics 现读 passed=37 missing=5，缺格全在 e3_as05）；磁盘 15%；补跑日志 grep FAILED/GAVE UP/signal 计数 0，双跑日志 grep PASS/DIFF/GAVE UP/DONE 计数 0。无动作。
- **22:58 巡检**（服务器时间）：补跑队列存活（PID 4026260），4 runner 在跑 e3_as05（ours/secure_load/secure_first_fit 已跑 16h43m，secure_random_fit 15h51m），secure_locality 排队；双跑队列存活（PID 4124838，闸门等待中，日志仅 waiting 行）；进度 **37/42**（extract_metrics 现读 passed=37 missing=5，缺格全在 e3_as05）；磁盘 15%；补跑日志 grep FAILED/GAVE UP/signal 计数 0，双跑日志 grep PASS/DIFF/GAVE UP/DONE 计数 0。无动作。
- **22:28 巡检**（服务器时间）：补跑队列存活（PID 4026260），4 runner 在跑 e3_as05（ours/secure_load/secure_first_fit 已跑 16h13m，secure_random_fit 15h21m），secure_locality 排队；双跑队列存活（PID 4124838，闸门等待中，日志仅 waiting 行）；进度 **37/42**（extract_metrics 现读 passed=37 missing=5，缺格全在 e3_as05）；磁盘 15%；补跑日志 grep FAILED/GAVE UP/signal 计数 0，双跑日志 grep PASS/DIFF/GAVE UP/DONE 计数 0。无动作。
- **21:58 巡检**（服务器时间）：补跑队列存活（PID 4026260），4 runner 在跑 e3_as05（ours/secure_load/secure_first_fit 已跑 15h43m，secure_random_fit 14h51m），secure_locality 排队；双跑队列存活（PID 4124838，闸门等待中，日志仅 waiting 行）；进度 **37/42**（extract_metrics 现读 passed=37 missing=5，缺格全在 e3_as05）；磁盘 15%；补跑日志 grep FAILED/GAVE UP/signal 计数 0，双跑日志 grep PASS/DIFF/GAVE UP/DONE 计数 0。无动作。
- **21:28 巡检**（服务器时间）：补跑队列存活（PID 4026260），4 runner 在跑 e3_as05（ours/secure_load/secure_first_fit 已跑 15h13m，secure_random_fit 14h21m），secure_locality 排队；双跑队列存活（PID 4124838，闸门等待中，日志仅 waiting 行）；进度 **37/42**（extract_metrics 现读 passed=37 missing=5，缺格全在 e3_as05）；磁盘 15%；补跑日志 grep FAILED/GAVE UP/signal 计数 0，双跑日志 grep PASS/DIFF/GAVE UP/DONE 计数 0。无动作。
- **20:58 巡检**（服务器时间）：补跑队列存活（PID 4026260），4 runner 在跑 e3_as05（ours/secure_load/secure_first_fit 已跑 14h43m，secure_random_fit 13h51m），secure_locality 排队；双跑队列存活（PID 4124838，闸门等待中，日志仅 waiting 行）；进度 **37/42**（extract_metrics 现读 passed=37 missing=5，缺格全在 e3_as05）；磁盘 15%；补跑日志 grep FAILED/GAVE UP/signal 计数 0，双跑日志 grep PASS/DIFF/GAVE UP/DONE 计数 0。无动作。
- **12-10 09:45 巡检**（服务器时间）：补跑队列存活（PID 4026260，663202 为其 worker 子 shell，非重复队列）；e3_as05 四格已 REPAIRED（secure_load 03:39 / secure_first_fit 05:12 / secure_random_fit 05:24 / ours 06:44，全 attempt 1），最后一格 secure_locality 在跑（PID 663207，已 6h06m，CPU 时间≈墙钟）；进度 **41/42**（extract_metrics 现读，missing=1 仅 e3_as05/secure_locality）；磁盘 15%；补跑日志 grep FAILED/GAVE UP/signal 计数 0，尚无 REPAIR QUEUE DONE。双跑/followup/smoke 进程均不存在（pgrep 空，符合 12-10 延后安排）。无动作。参考：e3 其余 FusedReplay 格耗时 1284–1469 min，locality 在 e2 比 ours 快 ~25%，预计今晚收尾。
- **20:28 巡检**（服务器时间）：补跑队列存活（PID 4026260），4 runner 在跑 e3_as05（ours/secure_load/secure_first_fit 已跑 14h13m，secure_random_fit 13h21m），secure_locality 排队；双跑队列存活（PID 4124838，闸门等待中，日志仅 waiting 行）；进度 **37/42**（extract_metrics 现读，missing=5 全在 e3_as05）；磁盘 15%；补跑日志 grep FAILED/GAVE UP/signal 计数 0，双跑日志 grep PASS/DIFF/GAVE UP/DONE 计数 0。无动作。
- **19:58 巡检**（服务器时间）：补跑队列存活（PID 4026260），4 runner 在跑 e3_as05（ours/secure_load/secure_first_fit 已跑 13h43m，secure_random_fit 12h51m），secure_locality 排队；双跑队列存活（PID 4124838，闸门等待中，日志仅 waiting 行）；进度 **37/42**（extract_metrics 现读 passed=37 missing=5，缺格全在 e3_as05）；磁盘 15%；补跑日志 grep FAILED/GAVE UP/signal 计数 0，双跑日志 grep PASS/DIFF/GAVE UP/DONE 计数 0。注：runner 耗时已超原估"当晚 21:00–24:00 收尾"，但仍在合理区间（high 档 155–193 min × as=0.5 放大 5–7 倍 ≈ 13–22h），档案 3.6 已注明该耗时未知，不算异常。无动作。
- **19:29 巡检**（服务器时间）：补跑队列存活（PID 4026260），4 runner 在跑 e3_as05（ours/secure_load/secure_first_fit 已跑 13h13m，secure_random_fit 12h21m），secure_locality 排队；双跑队列存活（PID 4124838，闸门等待中，日志仅 waiting 行）；进度 **37/42**（extract_metrics 现读 passed=37 missing=5，缺格全在 e3_as05）；磁盘 15%；补跑日志 grep FAILED/GAVE UP/signal 计数 0，双跑日志 grep PASS/DIFF/GAVE UP/DONE 计数 0。无动作。
- **18:58 巡检**（服务器时间）：补跑队列存活（PID 4026260），4 runner 在跑 e3_as05（ours/secure_load/secure_first_fit 已跑 12h43m，secure_random_fit 11h51m），secure_locality 排队；双跑队列存活（PID 4124838，闸门等待中，日志仅 waiting 行）；进度 **37/42**（extract_metrics 现读 passed=37 missing=5，缺格全在 e3_as05）；磁盘 15%；补跑日志 grep FAILED/GAVE UP/signal 计数 0，双跑日志 grep PASS/DIFF/GAVE UP/DONE 计数 0。无动作。
- **18:28 巡检**（服务器时间）：补跑队列存活（PID 4026260），4 runner 在跑 e3_as05（ours/secure_load/secure_first_fit 已跑 12h13m，secure_random_fit 11h21m），secure_locality 排队；双跑队列存活（PID 4124838，闸门等待中，日志仅 waiting 行）；进度 **37/42**（extract_metrics 现读 passed=37 missing=5，缺格全在 e3_as05）；磁盘 15%；补跑日志 grep FAILED/GAVE UP/signal 计数 0，双跑日志 grep PASS/DIFF/GAVE UP/DONE 计数 0。无动作。
- **17:58 巡检**（服务器时间）：补跑队列存活（PID 4026260），4 runner 在跑 e3_as05（ours/secure_load/secure_first_fit 已跑 11h43m，secure_random_fit 10h51m），secure_locality 排队；双跑队列存活（PID 4124838，闸门等待中，日志仅 waiting 行）；进度 **37/42**（extract_metrics 现读 passed=37 missing=5，缺格全在 e3_as05）；磁盘 15%；补跑日志 grep FAILED/GAVE UP/signal 计数 0，双跑日志 grep PASS/DIFF/GAVE UP/DONE 计数 0。无动作。
- **17:28 巡检**（服务器时间）：补跑队列存活（PID 4026260），4 runner 在跑 e3_as05（ours/secure_load/secure_first_fit 已跑 11h13m，secure_random_fit 10h21m），secure_locality 排队；双跑队列存活（PID 4124838，闸门等待中，日志仅 waiting 行）；进度 **37/42**（extract_metrics 现读 passed=37 missing=5，缺格全在 e3_as05）；磁盘 15%；补跑日志 grep FAILED/GAVE UP/signal 计数 0，双跑日志 grep PASS/DIFF/GAVE UP/DONE 计数 0。无动作。
- **16:58 巡检**（服务器时间）：补跑队列存活（PID 4026260），4 runner 在跑 e3_as05（ours/secure_load/secure_first_fit 已跑 10h43m，secure_random_fit 9h51m），secure_locality 排队；双跑队列存活（PID 4124838，闸门等待中，日志仅 waiting 行）；进度 **37/42**（extract_metrics 现读 passed=37 missing=5，缺格全在 e3_as05）；磁盘 15%；补跑日志 grep FAILED/GAVE UP/signal 计数 0，双跑日志 grep PASS/DIFF/GAVE UP/DONE 计数 0。无动作。
- **15:58 巡检**（服务器时间）：补跑队列存活（PID 4026260），4 runner 在跑 e3_as05（ours/secure_load/secure_first_fit 已跑 9h43m，secure_random_fit 8h51m），secure_locality 排队；双跑队列存活（PID 4124838，闸门等待中，日志仅 waiting 行）；进度 **37/42**（extract_metrics 现读 passed=37 missing=5，缺格全在 e3_as05）；磁盘 15%；补跑日志 grep FAILED/GAVE UP/signal 计数 0，双跑日志 grep PASS/DIFF/GAVE UP/DONE 计数 0。无动作。
- **15:28 巡检**（服务器时间）：补跑队列存活（PID 4026260），4 runner 在跑 e3_as05（ours/secure_load/secure_first_fit 已跑 9h13m，secure_random_fit 8h21m），secure_locality 排队；双跑队列存活（PID 4124838，闸门等待中，日志仅 waiting 行）；进度 **37/42**（extract_metrics 现读 passed=37 missing=5，缺格全在 e3_as05）；磁盘 15%；补跑日志 grep FAILED/GAVE UP/signal 计数 0，双跑日志 grep PASS/DIFF/GAVE UP/DONE 计数 0。无动作。
- **14:58 巡检**（服务器时间）：补跑队列存活（PID 4026260），4 runner 在跑 e3_as05（ours/secure_load/secure_first_fit 已跑 8h43m，secure_random_fit 7h51m），secure_locality 排队；双跑队列存活（PID 4124838，闸门等待中，日志仅 waiting 行）；进度 **37/42**（extract_metrics 现读 passed=37 missing=5，缺格全在 e3_as05）；磁盘 15%；补跑日志 grep FAILED/GAVE UP/signal 计数 0，双跑日志 grep PASS/DIFF/GAVE UP/DONE 计数 0。无动作。
- **14:28 巡检**（服务器时间）：补跑队列存活（PID 4026260），4 runner 在跑 e3_as05（ours/secure_load/secure_first_fit 已跑 8h13m，secure_random_fit 7h21m），secure_locality 排队；双跑队列存活（PID 4124838，闸门等待中，日志仅 waiting 行）；进度 **37/42**（extract_metrics 现读 passed=37 missing=5，缺格全在 e3_as05）；磁盘 15%；补跑日志 grep FAILED/GAVE UP/signal 计数 0，双跑日志 grep PASS/DIFF/GAVE UP/DONE 计数 0。无动作。
- **13:58 巡检**（服务器时间）：补跑队列存活（PID 4026260），4 runner 在跑 e3_as05（ours/secure_load/secure_first_fit 已跑 7h43m，secure_random_fit 6h51m），secure_locality 排队；双跑队列存活（PID 4124838，闸门等待中，日志仅 waiting 行）；进度 **37/42**（extract_metrics 现读 passed=37 missing=5，缺格全在 e3_as05）；磁盘 15%；补跑日志 grep FAILED/GAVE UP/signal 计数 0，双跑日志 grep PASS/DIFF/GAVE UP/DONE 计数 0。无动作。
- **13:28 巡检**（服务器时间）：补跑队列存活（PID 4026260），4 runner 在跑 e3_as05（ours/secure_load/secure_first_fit 已跑 7h13m，secure_random_fit 6h21m），secure_locality 排队；双跑队列存活（PID 4124838，闸门等待中，日志仅 waiting 行）；进度 **37/42**（extract_metrics 现读 passed=37 missing=5，缺格全在 e3_as05）；磁盘 15%；补跑日志 grep FAILED/GAVE UP/signal 计数 0，双跑日志 grep DIFF/GAVE UP 计数 0。无动作。
- **12:58 巡检**（服务器时间）：补跑队列存活（PID 4026260），4 runner 在跑 e3_as05（ours/secure_load/secure_first_fit 已跑 6h43m，secure_random_fit 5h51m），secure_locality 排队；双跑队列存活（PID 4124838，闸门等待中，日志仅 waiting 行）；进度 **37/42**（extract_metrics 现读 passed=37 missing=5，缺格全在 e3_as05）；磁盘 15%；补跑日志 grep FAILED/GAVE UP/signal 计数 0。无动作。
- **12:28 巡检**（服务器时间）：补跑队列存活（PID 4026260），4 runner 在跑 e3_as05（ours/secure_load/secure_first_fit 已跑 6h13m，secure_random_fit 5h21m），secure_locality 排队；双跑队列存活（PID 4124838，闸门等待中，日志仅 waiting 行）；进度 **37/42**（extract_metrics 现读 passed=37 missing=5，缺格全在 e3_as05）；磁盘 15%；补跑日志 grep FAILED/GAVE UP/signal 计数 0。无动作。
- **11:58 巡检**（服务器时间）：补跑队列存活（PID 4026260），4 runner 在跑 e3_as05（ours/secure_load/secure_first_fit 已跑 5h43m，secure_random_fit 4h51m），secure_locality 排队；双跑队列存活（PID 4124838，闸门等待中，日志仅 waiting 行）；进度 **37/42**（extract_metrics 现读 passed=37 missing=5，缺格全在 e3_as05）；磁盘 15%；补跑日志 grep FAILED/GAVE UP/signal 计数 0。无动作。
- **11:28 巡检**（服务器时间）：补跑队列存活（PID 4026260），4 runner 在跑 e3_as05（ours/secure_load/secure_first_fit 已跑 5h13m，secure_random_fit 4h21m），secure_locality 排队；双跑队列存活（PID 4124838，闸门等待中，日志仅 waiting 行）；进度 **37/42**（extract_metrics 现读 passed=37 missing=5，缺格全在 e3_as05，m66 两波 14/14）；磁盘 15%；补跑日志 grep FAILED/GAVE UP/signal 计数 0。无动作。
- **10:58 巡检**（服务器时间）：补跑队列存活（PID 4026260），4 runner 在跑 e3_as05（ours/secure_load/secure_first_fit 已跑 4h43m，secure_random_fit 3h51m），secure_locality 排队；双跑队列存活（PID 4124838，闸门等待中，日志仅 waiting 行）；进度 **37/42**（extract_metrics 现读，缺 5 格全在 e3_as05，与预期一致）；磁盘 15%；补跑日志 grep FAILED/GAVE UP/signal 计数 0。无动作。
- **10:28 巡检**（服务器时间）：补跑队列存活（PID 4026260），4 runner 在跑 e3_as05（ours/secure_load/secure_first_fit 已跑 4h13m，secure_random_fit 3h21m），secure_locality 排队；双跑队列存活（PID 4124838，闸门等待中，日志仅 waiting 行）；进度 **37/42**（extract_metrics 现读，缺 5 格全在 e3_as05，与预期一致）；磁盘 15%；补跑日志 grep FAILED/GAVE UP/signal 计数 0。无动作。
- **09:58 巡检**（服务器时间）：补跑队列存活（PID 4026260），4 runner 在跑 e3_as05（ours/secure_load/secure_first_fit 已跑 3h43m，secure_random_fit 2h51m），secure_locality 排队；双跑队列存活（PID 4124838，闸门等待中，日志仅 waiting 行）；进度 **37/42**（extract_metrics 现读，缺 5 格全在 e3_as05，与预期一致）；磁盘 15%；日志无 FAILED/GAVE UP/signal。无动作。
- **09:29 巡检**（服务器时间）：补跑队列存活（PID 4026260），4 runner 在跑 e3_as05（ours/secure_load/secure_first_fit 已跑 3h13m，secure_random_fit 2h21m），secure_locality 排队；双跑队列存活（PID 4124838，闸门等待中，日志仅 waiting 行）；进度 **37/42**（缺 5 格全在 e3_as05，与预期一致）；磁盘 15%；日志无 FAILED/GAVE UP/signal。无动作。注：`pgrep -fc "src/ccf/experiments/run_"` 会把巡检自身的 ssh 命令串计入（显示 5），已用 ps 核实真实 runner 为 4。
- **08:59 巡检**：补跑队列存活（PID 4026260），4 runner 在跑 e3_as05（ours/secure_load/secure_first_fit 已跑 2h44m，secure_random_fit 1h52m），secure_locality 排队；双跑队列存活（PID 4124838，闸门等待中）；进度 **37/42**（缺 5 格全在 e3_as05，与预期一致）；磁盘 15%；日志无 FAILED/GAVE UP/signal。无动作。

- 原聊天窗口异常，**队列无损失**（队列都在服务器端）；监控已重挂到新窗口（事件 + 10 min 心跳）
- 主队列 `queue_revision.sh` 已结束（05:21 `ALL DONE`）
- **补跑队列 `queue_repair_par.sh` 正在跑**（06:15 起，PID 4026260），`REPAIR_JOBS=4`，预计当晚 21:00–24:00 收尾
  - 在跑 4 格（全为 e3_as05）：`ours`、`secure_load`、`secure_first_fit`（06:15 起）、`secure_random_fit`（07:07 起）
  - 排队 1 格：`e3_as05/secure_locality`
  - 日志 `~/ccf-repro-20261208/queue_repair.log`：全部 attempt 1、无 FAILED → 06:15 以来无新崩溃
  - 该路径直接调 runner、**无超时限制**，不会再被 4 小时砍掉
- 注意：此窗口 `sudo -n` 要密码、`dmesg_restrict=1`，**dmesg 暂不可读**，崩溃判断以补跑日志为准
- **定时巡检任务已建**（本地 cron，id `a5bc44f2-18b6-401f-be2d-549baa6b378a`，每 30 min，12-11 18:00 过期）：严重故障（队列死且有缺格 / GAVE UP / 磁盘满）直接重启补跑队列并按需重挂双跑闸门，次要异常只记档案；每次更新本节，两队列全 DONE 后做盘点
- **收尾链（2026-12-10 用户批准"这次结束就接着跑"）**：`probe/queue_followup.sh`（md5 `514c5aa6f5f5`）单进程串行：闸门等补跑 PID 4026260 → stage1 六格缺 protocol 的旧 SOTA（00/03/07 × rubick/espresso）用论文参数重跑进新树 `~/ccf-followup-20261210/`、比哈希、写 PROVENANCE（~1h）→ stage2 以 `VERIFY_SKIP_GATE=1` 接管双跑队列。**双跑 SKIP 扩为**：m66_05/ours、e1_medium/secure_first_fit（已证）、**e3_as05 五个 FusedReplay 格（用户拍板不补：每格 ~22h 没必要）**；e3 的 rubick/espresso 保留。整链 ~14h，12-11 白天完。旧双跑进程 4124838 已按 PID 停（改由链内启动，防 8 路并行）。smoke：链脚本真跑 03:rubick 单格验证中。
- 双跑验证队列**已挂**（见 8.3）
- 监控已挂（心跳能识别 `queue_repair.sh` 和 `queue_repair_par.sh` 两个名字；双跑队列另有独立监控）

### 8.4 补跑收尾覆盖盘点表（2026-12-11 01:15 UTC，check_case.py 逐格现跑）

42 格（6 波次 × 7 方法）全部 OK，消融格 OK。extract_metrics 现读 passed=42 missing=0。

| 波次 | ours | secure_load | secure_first_fit | secure_random_fit | secure_locality | rubick | espresso |
|---|---|---|---|---|---|---|---|
| m66_05 | OK | OK | OK | OK | OK | OK | OK |
| m66_15 | OK | OK | OK | OK | OK | OK | OK |
| e1_medium | OK | OK | OK | OK | OK | OK | OK |
| e2_seed1 | OK | OK | OK | OK | OK | OK | OK |
| e2_seed2 | OK | OK | OK | OK | OK | OK | OK |
| e3_as05 | OK | OK | OK | OK | OK | OK | OK |

消融：`e1_medium/ablation/no_trusted_sharing_protection` OK（0% 六消融在 legacy 树，见 8.2，6/6 OK）。

e3_as05 七方法关键数（本轮 extract_metrics 现读，rejected / assignments sha 前 12 位 / 耗时 min）：

| 方法 | rejected | sha | 耗时(min) |
|---|---|---|---|
| ours | 40149 | 0b9897245b9a | 1468.8 |
| secure_load | 39641 | bbe204d9b333 | 1284.0 |
| secure_first_fit | 44034 | 20f664dbee2b | 1376.6 |
| secure_random_fit | 42041 | f29b9d811122 | 1337.4 |
| secure_locality | 40277 | b324d083a416 | 1261.3 |
| rubick | 47021 | 37081bda4cb3 | 102.6 |
| espresso | 48251 | 4a472d8f23b2 | 51.3 |

补跑队列 6 格全 attempt 1 成功、无 FAILED/GAVE UP/signal；e3 表可写论文（00:45 巡检记录已写入 6.10 + Table 12）。双跑/followup 仍延后到交导师之后。

### 8.1 队列闸门的坑（已修）

闸门原先用裸文件名 `pgrep -f "run_single_method_parallel[.]py"` 等 runner 退出，但日志监控进程自己的命令行里就含这个字符串 → **永久死锁**。已改为匹配脚本路径 `src/ccf/experiments/...`，并验证新 pattern 在监控存活时匹配数为 0。旧的串行 `queue_repair.sh` 里仍是老 pattern，**不要再用它**。

### 8.3 双跑比对队列（2026-12-09 08:10 挂上，闸门等待中）

- 脚本 `probe/queue_verify_par.sh`，4 并行，PID 4124838，日志 `~/ccf-verify-20261209.log`
- **闸门按 PID 等补跑队列**（`VERIFY_WAIT_PID=4026260`）+ 等所有 runner 退出；不再按脚本名 pgrep，因为监控进程的命令行里就含队列名，会永久死锁（见 8.1）
- 输出写到**新树** `~/ccf-verify-20261209/`，**绝不覆盖原结果**——出现 DIFF 时两边都得留在盘上才能查
- 准入两条：原格 `check_case.py` 通过 **且** 有 `protocol.json`。没有参数记录的格子重跑出来的差异无法解释，所以 **6 处旧 SOTA 结果（缺 protocol.json）自动排除在外**
- 已排除 `m66_05/ours`（早前已重跑一致）
- 排序：先跑 rubick/espresso（分钟级，一小时内就能暴露"调用写错"或"某方法本身不确定"），再跑 FusedReplay，**e3_as05 排最后**（耗时未知）
- 规模实测（`cost_estimate.py`）：已完成 37 格合计 **53.1 核小时** → 4 并行约 **13–15 小时**墙钟；e3_as05 的 5 个 FusedReplay 格耗时仍未知，rubick 在 as=0.5 是平时的 5.4–7.3 倍

**挂前 smoke（`probe/smoke_verify.sh`，2000 任务，独立临时树，已删）：**
- 正臂：同参数重跑 `m66_05/espresso`（SOTA 路径）与 `m66_05/ours`（FusedReplay 路径）→ 两条路径都 **PASS**（哈希逐字节一致）
- 反臂（阴性对照）：只把 `--arrival-scale` 改成 0.5 → **DIFF**，证明参数真生效、比对真能抓差异
- smoke 抓到并修掉两个我自己的 bug：① `VERIFY_SKIP=""` 被 `${VAR:-default}` 当成未设置吃掉，导致 FusedReplay 那条臂**根本没跑到**（改成 `${VAR-default}`）；② 队首 SOTA 阶段忽略 `VERIFY_METHODS` 过滤，会跑调用方没要的格子

### 8.2 全量审计结果（2026-12-09 06:30）

| 类别 | 状态 |
|---|---|
| 返修链 | 36/42 通过 + 消融 OK；缺的 6 格全在补跑队列里，**无遗漏** |
| 0% 基线 | 7/7 有结果，但 `rubick` / `espresso` **缺 `protocol.json`** |
| 0% 消融（12-07） | 6/6 OK（full / no_graph / no_communication_score / no_behavior / no_trusted_sharing_protection / no_cabin_pressure） |
| 多窗口 window_03 / window_07 | 各 5/7 通过；`rubick` / `espresso` 同样缺 `protocol.json` |

**数据无缺口。** 记录缺口 6 处，全是旧的 SOTA 结果只有 `complete.json` + `assignments.csv`、没有参数记录（audit 和 `assignments_sha256` 仍在，哈希自洽可验）。**已决定先搁置，后面再补**（rubick/espresso 每格 3–20 分钟，但重跑会覆盖现有结果）。

## 9. 待拍板 / 待办

0.7 **收尾清理（12-11 02:05）**：补跑 DONE 后服务器空闲（load 0.31）；事件监控已停、服务器残留 tail 按 PGID 清零；巡检 cron `a5bc44f2` 已删除。**双跑/followup 链脚本在盘待命**（`probe/queue_followup.sh`，md5 `514c5aa6f5f5`），交导师后由用户发话再挂；旧补跑 PID 4026260 已退出，闸门会自动放行（机器空闲时），直接 nohup 挂即可。

0.8 **Table 7 删除（12-11，用户拍板）**：昨日瘦身后只剩无约束三列，与 Table 6 拒绝块视觉重复 → 整表删除，七方法无约束拒绝率折进 6.6 正文一句；带型号披露保留正文+原 Table 8（现 **Table 7**）。顺延：failures=8、seeds=9、medium=10、overload=11、ablation=12。19 页、0 error/0 Overfull/0 未定义引用。

0.5 **07 窗劣势诊断（2026-12-10，probe/diag07_avoidable.py，服务器已跑）**：拒绝时刻 avoidable=0（无整台空闲可行机器，两方法×00/07 全一致）；但碎片化占主导——CCF 07 带型号 242 拒中 185 碎片（总空闲 GPU≥需求、单台装不下），first-fit 61 中 25；无约束 CCF 1171/1171 碎片。行为差：CCF 闲置 83 台（全为非 GPU），first-fit 闲置 926 台含 843 台 GPU 整机（固定顺序装填）。机制=spread-vs-pack：池子越小越怕碎（型号池几十台→每窗都差、07 垫底）；07 负载最重→碎片淹到无约束可信池→总量也输。trust 全表由 rank_key(0,"trust") 重建、与产物 0 偏差。观察级机制，**未写入论文**（用户指示先不改描述）。

0. **已完成实验写入论文（2026-12-10）**：`tse_v3/sn-article.tex` 新增 6.7 失效（Table 9）/ 6.8 标签种子（Table 10）/ 6.9 medium 配置+保护消融（Table 11），Limitations 重写，摘要/引言/结论同步；18 页、0 error/0 Overfull/0 未定义引用。**medium 消融结论：关保护 408→474（更差），ordinary_on_trusted 26,952→75,232，保护在 medium 可观测；"保护致排序翻转"假设被证伪**；medium 完整排序 first_fit 0 < random_fit 90 < espresso 227 < rubick 326 < **ours 408（第 5）** < locality 412 < load 457。e3_as05 齐后需更新 Limitations 的动态负载句。

1. **6 格补跑收尾后做覆盖盘点**（预计 12-09 21:00–24:00）
2. **双跑验证队列已排**（用户 12-09 08:0x 指令"把之前讨论要补的实验也串进来"，选定只串双跑比对）：闸门等补跑队列，13–15 小时，详见 8.3。**收尾后要做 PASS/DIFF 盘点**
3. **6 处 `protocol.json` 缺失**（0% 的 rubick/espresso、window_03 和 window_07 的 rubick/espresso）——**已决定先搁置**；双跑队列也把它们排除在外（无参数记录，差异无法解释）
4. **0% 表口径**：四个 `secure_*` 来自 pilot 模型那批，是否受权重影响未验证
5. `e1_medium` 排序翻转的机制假设，用已完成的 `no_trusted_sharing_protection` 消融检验（尚未分析）
6. **`run_multi_window.py:89` 的 `timeout=14400` 是写死的**，换更重的工况就会再砍——建议改成参数或调大（未动，等指令）
7. 论文侧：M66 结果 + 失效模型描述；Limitations(M25) 写明失效/异构/动态负载各自做到哪一步；medium 档翻转和等待换拒绝的 tradeoff 如实报
8. 硬件：是否降 XMP / 刷 BIOS（需重启，会打断队列）——不替用户决定

## 10. 怎么复核这份记录

```bash
# 覆盖盘点
ssh leosue@10.0.0.1 'cd ~/ccf-code-project/code && \
  python3 probe/extract_metrics.py ~/ccf-repro-20261208 \
  m66_05 m66_15 e1_medium e2_seed1 e2_seed2 e3_as05'

# 0% 基线
ssh leosue@10.0.0.1 'cd ~/ccf-code-project/code && \
  python3 probe/extract_legacy.py ~/ccf-paper-v2/results parallel_window00 sota_window00'

# 单格校验
ssh leosue@10.0.0.1 'cd ~/ccf-code-project/code && \
  python3 probe/check_case.py ~/ccf-repro-20261208/m66_05/window_00/ours'
```

注意：`parallel_388k` 只有 `protocol.json`，没有 `complete.json`，**不是**可用的 0% 结果。

## 11. 公开仓库全量同步（2026-12-11，用户批准"code 全量推＋md 改"）

- 起因：第三轮模型审计抓出论文 Code Availability 指向的 github.com/Wingspeg/ccf 旧打包快照**缺失效模型与 arrival_scale/scenario 参数**，表 8–11 无法用公开代码复现；README 旧免责声明当时仍属实。
- 核验：重跑 protocol（m66_05/e3_as05 的 ours）`code_hashes` 9 个文件与本地 code/ 树 SHA-256 **逐一相同**；SOTA 路径 protocol 的 code_hashes 为空（已知缺陷），其行为证据是 0% rubick/espresso 逐字节重跑。
- 动作：真仓库克隆（旧本地 CCF-scheduler 克隆是 v0.1.0 旧史，不可用，已还原其 README）→ rsync 本地全量树（保留仓库独有 select_windows.py/provenance.py 及其测试，删过期 scheduling/audit_fused_scheduler.py 副本，两个仓库独有测试补路径自举）→ 单测 **142 全过** → 英文 README 重写（Verification status：42 格重跑审计＋6 格逐字节＋9 文件哈希表；移除旧免责声明）→ 敏感串扫描无真实密钥 → 推送 **9318d39..ad7adcf**。
- 推送后现验：raw README 含 Verification status；公开 fused_scheduler.py 含 `_build_failure_schedule`，sha256 前缀 `32ecc2995aacb00f` 与重跑协议一致。
- 本地 code/README.md 同步加"验证状态（2026-12-11）"节。EXPERIMENT_RECORD.md 本身随全量树公开（无敏感串，仅"sudo 需密码"说明与测试夹具字符串）。
