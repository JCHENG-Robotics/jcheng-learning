# Recording session semantics

状态：**已实现并本地测试**（`src/jcheng_learning/native/session.py`，
`tests/test_recording_session.py` 14 项）。不写数据集、不改 schema、不触硬件。
来源：ERCS JCR-MMR-002 事件流审计（报告
`jcheng-research/reports/20261203-ercs-jcr-mmr-002-event-stream.md`，第 10 节倒数第二条）。

## 1. 为什么需要这一层

原生存储（`native/writer.py`）只回答"怎么写"，不回答"谁可以录、什么会挡住下一集、
缓冲满了怎么办"。缺这一层时，两个消费者可以同时开两个集、写出一份"两个集都自称
完整且内容重叠"的数据；一次崩溃留下的半截集在目录里和完整集长得一样。

ERCS 在 JCR-MMR-002 侧把这件事拆成四条语义。它们本身只到"软件/仿真通过"（报告 §8），
所以这里吸收的是**语义**，不是证据。

## 2. 四条规则与实现

| 规则 | 实现 | 拒绝码 |
|---|---|---|
| 集的身份是 `(episode_id, consumer_token)` | `begin()` 记录两者；`ack()` 只接受开集的那个 token | `consumer_mismatch` |
| 已封存未 ACK 的集挡住下一集 | `finish()` → `sealed`；`begin()` 在 `sealed` 下拒绝 | `episode_unacked` |
| 关闭录制共用同一状态机、不写 Episode | `enabled=False`：`finish()` 返回 `output=False` 并直接回 idle（没有消费者需要确认） | — |
| 缓冲满 fail-closed | `append()` 到 `capacity` 后把会话置 `failed` 并抛错；`finish()` 从此拒绝 | `buffer_full` |

补充两条来自"崩溃不能自动猜"：

- 加载时状态文件仍是 `recording` → 视为 `crashed`（上个进程死了），`begin()` 拒绝，
  只能 `abandon()` 显式放弃；
- 状态文件损坏或 schema 不符 → `failed`（`state_corrupt`），同样只能 `abandon()`。

状态机：

```
idle --begin--> recording --append*--> recording --finish(on)--> sealed --ack--> idle
                    |                                    └------finish(off)------> idle
                    |--buffer full--> failed --abandon--> idle
              (进程死) --> crashed --abandon--> idle
```

## 3. 用法

```python
from jcheng_learning.native import RecordingSession, NativeDatasetWriter

session = RecordingSession(episode_root, enabled=args.record, capacity=4096)
session.begin(episode_id, consumer_token="recorder-a")
for event in stream:
    session.append(event)          # buffer full -> RecordingRefused("buffer_full")
sealed = session.finish()
if sealed.output:
    writer.write_episode(...)       # 写盘仍是 NativeDatasetWriter 的职责
    session.ack("recorder-a")       # 确认后才允许下一集
```

`begin/append/finish` 抛 `RecordingRefused`，`reason` 是稳定码，可直接进日志与用例。

## 4. 明确不做的

1. **不持久化事件**。缓冲在内存里，进程崩溃时缓冲内容随进程消失——与 ERCS 自己承认的
   "producer 无持久 spool"同一个缺口。要补必须单独设计 spool，不在这一层。
2. **不改数据集 schema**。manifest / episode / provenance 三个 schema 未动，`reader`
   行为未变；`recording_state.json` 是本层自己的状态文件（`jcheng.recording-state.v1`）。
3. **不做多消费者仲裁**。一个目录一把锁、一个消费端一个 token；"谁该 ACK"仍是运维约定，
   不是本层能推断的。
4. **未在实机或仿真回放上跑过**。只有单元测试；双消费者与 SIGKILL 的 MVE（报告 §11）
   仍未运行。

## 5. 与原语料的关系

Dataset-ON/OFF 共享语义这一点，落在 `enabled` 上：关闭录制时 episode 身份、互斥、
容量上限全部照常校验，只是不产出目录。已有数据集（`jcheng.dataset.v1`）不需要迁移。
