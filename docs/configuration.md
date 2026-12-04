# 配置管理：路径、开关与运行时状态

## MiniMax M3.1 模块目录与迁移

模型侧实现集中在`hcu_sglang/models/minimax_m31/`，包内按职责使用`request_policy.py`、
`validation_errors.py`、`media_limits.py`、`reasoning_budget.py`、`multimodal_cp.py`、
`mooncake.py`及既有DSpark/HiSparse等模块。稳定插件入口仍为
`hcu_sglang.models.minimax_m31:register`，`SGLANG_PLUGINS=hcu_minimax_m31`和所有
环境变量不变；通用`hcu`入口引用同一组模块。

旧的内部导入`hcu_sglang.models.minimax_m31_request_policy`现对应
`hcu_sglang.models.minimax_m31.request_policy`，其他`minimax_m31_<职责>`同理。
仓内消费者和测试已同步；外部私有诊断脚本须显式迁移，未安装兼容import拦截器。
旧容器里的逐文件补丁/绝对路径不是新包部署接口，不能继续按旧位置覆盖单文件。
目录重构不修改运行中的服务；两入口/adapter组合的线上加载仍需后续验证。

## MiniMax M3.1 CP 多模态输入准备

`HCU_PLUGIN_MINIMAX_M31_MULTIMODAL_CP=auto` 跟随 `HCU_PREFILL_CP=1`，在 MiniMax
VLM 模型构造后仅补齐缺失的 `prepare_cp_inputs`。原 CP runner 分片前先调用上游
`prepare_mm_inputs`，避免直接文本 embedding 后绕过视觉编码；不覆盖已有入口，
保留 mRoPE、PP、缓存/offload/清理，已有纯文本 embedding 覆盖仍保留。`0` 不添加
入口，`1` 显式启用。两条正式插件入口共用，非 CP 的 IFB 不改变执行路径。
新增功能须经实际 CP RGB/媒体回归验证，不能把 CPU 投影等同线上验收。

## MiniMax M3.1 Mooncake 注册失败保护

`HCU_PLUGIN_MINIMAX_M31_MOONCAKE_REGISTRATION=auto` 默认按模型目录名匹配
MiniMax-M3.1-Flash，仅在 Mooncake manager 的缓冲区注册入口检查批量注册返回值。
`0` 保留当前有效原实现；`1` 对重命名目录显式启用。非整数零返回值立即报错，
不让初始化在部分 MR 状态下继续；原异常不吞掉，不自动重试/补注册，不改 region
过滤、去重、引擎初始化、传输参数和系统 RDMA。成功返回零不等于所有原生设备的
MR 已验收，仍需要启动日志审计和实际 PD 请求。该保护通过 `hcu` 与
`hcu_minimax_m31` 的正式 Hook 聚合链注册，不直接改上游磁盘源码。

## MiniMax M3.1 推测输出预算计数

`HCU_PLUGIN_MINIMAX_M31_REASONING_BUDGET=auto` 默认仅对模型类型
`minimax_m3_vl` 且目录名匹配 MiniMax-M3.1-Flash 的模型启用；`0` 恢复原计数，
`1` 允许同模型类型的重命名目录。该 Hook 在 scheduler 的 reasoning token 更新入口，
仅将推测接受但超出请求 `max_new_tokens` 的尾部排除于计数及推理结束标记匹配；
不裁剪模型接受/KV序列、不修改HTTP usage、不禁用DSPARK、不改变生成预算。
未超过预算、其他模型与关闭策略均调用原函数并保留参数/返回/异常。

多token接受段另保存五个reasoning状态字段的轻量checkpoint，在原`Req.update_finish_state`
确定更早的stop/EOS边界后，恢复状态并仅用实际保留前缀重放原计数器；不改接受输出、KV、
finish状态或HTTP usage。其他模型/停用策略没有checkpoint，finish包装原样返回。
要求两个窄Hook配套且计数后立即调用finish；若接受长度或调用顺序变化则显式拒绝，不能静默继续。
单次stop-string、跨步匹配与EOS须分别回归，不把候选实现当作PD或全场景验收。
IFB/PD共享scheduler入口，PD实际链路、流式输出和正式评测需分别验收；
配置变更需重启相应自有worker，不能把离线投影通过记为线上通过。

> **本文用途**：区分工具参数、SGLang/adapter/plugin 配置的所有权，说明组合运行时的覆盖与记录规则。当前 `hcu_sglang/config.py` 与 `hcu_sglang/environ.py` 已含插件配置和注册逻辑；所有权及状态规范继续适用于当前实现。

## 1. 当前工具的路径配置

| 名称 | 含义 | 要求 |
|---|---|---|
| `REPO` | 当前方法库 | 在仓库根目录用 `pwd -P` 获取；执行 L0、工具测试和脚本的位置 |
| `OFFICIAL` | 指定 SGLang 官方工作树 | 固定 SHA；与清单工具的 official-ref 匹配 |
| `FORK` | DAS 来源树 | 审计保留 dirty；不能作为正式运行时 import 来源 |
| `PLUGIN` | 含业务实现的 plugin 树；当前实现可与 `REPO` 相同 | 当前包为 `hcu_sglang`；支持旧布局的工具按需显式选择 `--plugin-package` |
| `ARTIFACTS` | 本次审计/日志输出目录 | 建议位于 `REPO/artifacts/<task>`，不要落到来源树内 |
| `OUTPUT` | 源码回溯新输出树 | 不与任一输入相同、互为父目录或子目录 |
| `WHEEL` | 本次安装的 wheel 文件 | 安装前核对交付方 SHA256；不从旧任务目录自动选择 |
| `MODEL` / `SERVED_MODEL_NAME` | 模型目录 / 实际服务模型标识 | 按配方填写；响应校验使用服务返回的模型标识 |
| `CONTAINER` / `CONTAINER_USER` | 执行容器 / 合法的 UID:GID | 仅容器方式需要；镜像挂载内路径与宿主路径分别确认 |
| `SOURCE_ROOT` / `VLLM_SKILL_SOURCE` | 历史抽取来源根 / 原 vLLM Skill 根 | 仅来源溯源需要；JSON 中以变量占位符记录，不是工具默认路径 |

在仓库根目录准备本地配置：新建 `.env`，按上表填写本次任务需要的变量（如 `OFFICIAL`、`PLUGIN`、`ARTIFACTS`）及路径；已有 `.env` 时保留并编辑它。来源、产物和模型路径可位于任意目录，不要求互为同级。外部路径填写本机实际绝对路径，含空格的值使用引号。进入容器后按容器内可见位置配置，不能直接沿用宿主路径。

```bash
# 从当前方法库根目录执行；.env 只保存本机配置，已被 Git 忽略。
export REPO="$(pwd -P)"
test -e .env || touch .env
# 编辑 .env 后再加载；仅 source 自己维护、可信的配置文件。
set -a
. ./.env
set +a
# 按任务检查必需项，例如插件能力开发：
: "${OFFICIAL:?请在 .env 中设置官方源码路径}"
: "${PLUGIN:?请在 .env 中设置外部插件源码路径}"
: "${ARTIFACTS:?请设置本次证据目录}"
```

这些是手册中的 shell 变量，不是本库自动读取的环境变量接口。加载 `.env` 是显式操作；实际 CLI 参数以工具 `--help` 为准，设置 `PLUGIN` 不会自动启用运行时插件。只阅读文档或运行离线工具测试时无需配置外部路径。首次初始化插件只需现有官方源码与外部新工程目录；按对应指南检查所需输入。

临时安装或示例工程使用 `mktemp -d`，由系统及 `TMPDIR` 决定位置，不固定临时文件名。需要持久部署时显式指定可写安装目录。历史记录中的 `${REPO}`、`${SOURCE_ROOT}` 等是脱敏位置标识；来源清单仍保留原始版本及文件哈希，不自动解析占位符，也不把当前路径冒充历史路径。原始 ignored 运行日志保持原样，按任务单独保管。

共享文档、Skill、模板与代码不得包含个人目录、私人节点名称或固定任务临时目录。目录结构示意使用相对路径；外部输入用显式变量或 CLI 参数。操作系统接口（如 `/proc`）和标准 shebang 不属于用户目录配置。

## 2. 运行时配置所有权

### MiniMax M3.1 Flash 编码媒体大小保护（候选）

主要专项仍为 `hcu-plugin-dev`。输入为实际 processor/请求类型、目标模型配置、可写
落盘目录和远程安全策略；交付为窄 Hook、分块输入保护、离线证据及独立部署验证记录。
新增能力归 plugin，不修改 adapter，也不替换共享的上游下载器源码。

`HCU_PLUGIN_MINIMAX_M31_MEDIA_LIMITS` 默认 `0`，不注册任何媒体 Hook；`auto` 仅匹配
可信 processor 的 `hf_config.model_type=minimax_m3_vl` 和模型路径末级名
`MiniMax-M3.1-Flash`（允许量化后缀、大小写/下划线变体）。`1` 支持自定义路径名，
仍限制模型家族；其他值报错。开关在进程启动前设置，不支持热切换已有实例。
通过 `hcu` 或独立 `hcu_minimax_m31` 聚合入口注册该类的构造 AFTER 和处理 AROUND，
关闭或其他模型仍调用当前有效的原函数，不绕过 adapter 或前序合法 Hook。

启用后图片/视频原始编码大小分别不得超过 **10 MiB / 512 MiB**，等于边界允许。
bytes、严格 base64、base64 data URI、绝对本地普通文件、`file://` 与 HTTP(S) 按流
检查并保存为每请求私有临时文件；视频亦保留原先支持的相对本地文件入口。
本地文件在打开后 `fstat` 检查普通文件及大小，读取增长时继续计数。已解码数据、帧列表、
processor_output/precomputed_embedding 不重复编码；仅这些输入时直接保留原调用。
ImageData/VideoData 的 FPS、尺寸、detail、动态 patch、content_hash 等字段不丢弃；
请求拷贝保留实际 GenerateReqInput 的运行期属性，不修改原请求或冻结记录。

`HCU_PLUGIN_MINIMAX_M31_MEDIA_SPOOL_DIR` 必须为运营方配置的现有绝对可写目录。
不要放到容量不足的 tmpfs；单个请求按200图/20视频上界可接近 **12,240 MiB**，
四个同时在途请求可接近 **48,960 MiB**，尚未计解码张量、JSON/base64、缓存及系统余量。
本实现不擅自新增更严格的客户请求配额；磁盘不足仍是部署容量错误，不声称支持所有合法
最大组合。分块写盘避免下载器 `bytearray -> bytes` 的整份双拷贝，但不消除已经接收的
JSON/base64 常驻内存、原有并发解码开销或下游 tensor 内存。

默认远程下载继续继承进程的64MiB（或运营方配置）大小策略。
`HCU_PLUGIN_MINIMAX_M31_MEDIA_URL_LIMIT_MIB` 为可选的**本模型独立**正整数上限；
运营方明确设 `512` 才使本模型视频超过通用64MiB，图片仍不得超过10MiB。
此显式值替代本模型的通用远程大小上限，不能在未审查运营方原安全限制时盲设；未设则
继承更严格值，通用0不限时仍有本模型分类型上限。其他模型/音频的全局策略完全不改。
URL 使用当前上游 requests 的规范化和域名检查，逐跳校验重定向、声明长度、实际长度及
总下载截止时间；不通过临时修改共享全局上限实现放行。

构造 Hook 仅为目标 processor 的已有 IO executor 添加透明提交代理，不改变被提交的
classmethod、进程池或任务函数。请求局部 ContextVar 跟踪各自 futures；正常结束、
首个加载错误和取消后均等待已提交 IO 完成，再删除临时目录，避免早失败时其他加载线程
仍需打开已删除路径。取消可能因此延迟返回，仍需真实解码/异常/进程池和服务压测验收。
当前仅离线验证，不默认开启、不宣称直连IFB/真实Router/PD或正式精度验收已通过。

### MiniMax M3.1 Flash 请求策略

`HCU_PLUGIN_MINIMAX_M31_REQUEST_POLICY` 由 plugin 所有，通过通用 `hcu` 或独立
`hcu_minimax_m31` 入口注册 worker 的请求校验 AROUND Hook。默认 `auto`：仅当可信
`tokenizer_manager.model_config.hf_config.model_type` 为 `minimax_m3_vl`，且服务模型目录
末级名匹配 `MiniMax-M3.1-Flash`（可带量化等后缀，忽略大小写并兼容下划线）时生效。
客户端 `request.model` 不参与判定。自定义目录名需运营方明确设 `1`，但仍必须属于
`minimax_m3_vl` 家族；`0` 不注册策略，恢复当前有效的上游/adapter/前序 Hook 基线。
其他值在注册时报错。开关应在启动前设置，不承诺运行中热切换或撤销已注册 Hook。

策略补充 M3.1 Flash adaptive-only 约束，拒绝显式 `thinking.type=disabled`、模板关闭
别名及 `reasoning_effort=none/minimal`，也检查合并后的服务默认模板参数；不擅自重写
请求或提高输出预算。当前有效原校验先执行，原错误和异常保留。返回校验错误交由 worker
已有错误路径产生 HTTP 400，流式/非流式与 IFB/PD 共用同一接缝。

2026-12-03新增待部署的HTTP校验摘要候选也沿用该开关及两正式入口。
仅MiniMax M3.1 Flash的`/v1/chat/completions` Pydantic参数错误使用有界消息，
最多4096 UTF-8字节/16项，不回显媒体input或ctx；仍为原400和ErrorResponse。
其他模型、API或`0`保留有效旧handler，不改变有效请求或thinking预算。
此候选需要工作端重启与独立profile线上验证，当前CPU检查不代表已部署。

后续枚举补充将非空 effort 限定为 `low/medium/high/xhigh/max`，不再把 `ultra`、
数值或未知值静默降为默认。按 root、请求模板、服务默认的实际优先级校验，未生效的
低优先级 effort 不误伤有效请求；不改变其他模型或关闭策略时的当前有效基线。
这一补充经授权以单模块最小覆盖安装并重载；首次被实际外部容器GPU进程阻断，未发
诊断。后续用户确认资源独占，实时严格门禁通过后，在新独立目录完成固定13项HTTP：
保留旧十条原请求，增加root ultra、root 0.5及模板unknown，三项均返回枚举专属400；
总计七项拒绝、六项合法完整OK/stop，其中high的SSE和usage完整。串行、90秒/条、
无重试，共54 completion tokens；未再次重启服务，也未清除或续跑旧blocked实验。
这些仅证明本组IFB请求契约，不等于完整参数矩阵、五档复杂任务效果或真实PD验收。

该策略不修复 Router 反序列化时已丢失的字段，不能在 worker 重建客户端意图。
模型路径重命名、服务默认参数与请求覆盖优先级须在目标部署验收。当前已验证 CPU
契约，并在独立 IFB 容器安装三文件最小补丁、重载恢复健康。首次 HTTP 诊断被未知
GPU 记录阻断，未执行请求；后续记录消失、严格门禁通过后，在新结果目录执行固定
十条串行诊断，全部通过：四条非法关闭参数返回策略专属 HTTP 400，默认请求及五档
合法 effort 返回 HTTP 200、完整 `OK` 和正常 stop，其中 high 的 SSE 完整且包含 usage。
所有请求均保留原始响应、reasoning、final、token 和耗时；不要求简单请求必有可见
reasoning，也不能据此证明五档 effort 的复杂任务效果。真实 PD、模型重命名、完整
参数边界和正式精度仍未验收；详见[开发记录](hcu-sglang-development.md#11-30-m31-共有请求策略候选)。

| 配置来源 | 所有者 | plugin 接入原则 |
|---|---|---|
| `SGLANG_PLUGINS` 与框架参数 | pinned SGLang | 按该版本 loader/CLI 语义使用 |
| SGLang 自有 `Envs` / typed descriptor | pinned SGLang | 有对应 API 时使用 `.get()` / `.override()`，不在 Hook 中散落重复解析 |
| adapter 的配置/快关 | adapter | 引用其固定版本手册；不复制同名注册表或改写它的默认值 |
| plugin 自有能力开关 | plugin 实现 | 集中定义、记录类型/默认/支持条件，独立命名并可诊断 |
| NCCL / driver / launcher / OS 变量 | 外部依赖或部署 | 按所有者的接口消费，不擅自改变语义 |

本仓 `hcu_sglang` 已包含来源插件的配置开关和 `hcu` 入口；具体以当前代码为准，不假定存在统一的 `HCU_DISABLE_OPS` 或额外配置服务。

## 3. 新增配置的设计检查

| 检查项 | 要给出的答案 |
|---|---|
| 名称与类型 | 谁拥有；布尔/枚举/数值/字符串，取值范围是什么 |
| 默认与覆盖 | 未设置、显式设置和不支持环境下分别采用什么；显式用户值优先，非法或不支持值给出可诊断结果 |
| 生效阶段 | import 前、进程初始化、请求级还是 forward 级；修改后是否需重启 |
| 依赖与组合 | 需要哪个 adapter/vendor/official 版本；另一个仓是否影响同一状态 |
| 观察与回退 | 日志如何显示最终值、来源和选中路径；停用后回到哪条有效基线 |
| 测试 | 默认、显式覆盖、不支持/缺依赖、进程传播与恢复是否覆盖 |

优先用一个含义明确的配置，不增加彼此冲突的多个布尔项。使用目标版本实际存在的 API；不能因为 DAS Skill 讲了 RuntimeContext 就假定旧 official 也具备同名接口。

## 4. 配置与状态分层

```mermaid
flowchart LR
    E[启动参数与环境] --> C[解析后的进程配置]
    C --> R[资源/stream/buffer 生命周期]
    R --> F[请求与 per-forward 状态]
```

配置、进程资源和每步状态分开。融合 KV 写入标记属于 batch/layer 的生命周期，不放模块全局跨请求复用；Graph 的动态输入不能只在 Python capture 时赋值。若 pinned 版本有 publish/override 机制，按其生命周期写入并记录来源。

平台判定也有所有权：adapter 可能向 SGLang 暴露 CUDA 语义，而真实 torch/编译器仍是 HIP。plugin 的硬件能力判定应使用足够直接且被验证的设备/依赖信息，不能只凭某个 SGLang `is_cuda()` 推断物理设备与 vendor 符号。

V3 的外部运行时输出实际引入 `HCU_PLUGIN_MINIMAX_OPT`，由 `--minimax-opt` 在构造配置前设置并继承给 worker；在 ServerArgs 上仅提供兼容读取，不写冻结记录。该接口最初属于外部 runtime 0.3.0，当前迁入实现见 `hcu_sglang/config.py`；历史行为与验收边界见 [V3 手册](v3-runtime-validation.md)。

官方配置记录可能是 msgspec Struct，不要仅靠 dataclasses.is_dataclass 判断；使用 pinned 版本的 `arg_utils.is_record`/record_fields。CLI 解析后还要 resolve_once 才算完成配置解析。

### 当前 custom all-reduce 参数

当前 HCU 插件提供 `--custom-all-reduce-backend {auto,native,aiter,off}`，默认 `auto`。官方0.5.22的原始 ServerArgs/comm记录没有该字段，插件在 CLI 构造原始记录之前消费参数，并用内部 `HCU_PLUGIN_CUSTOM_ALL_REDUCE_BACKEND` 继承到 worker；不向冻结输入或 `get_exec().comm` 补写属性。直接构造官方 `ServerArgs(custom_all_reduce_backend=...)` 不是已支持接口；程序化调用应在初始化 engine 前使用 `hcu_sglang.config.configure_custom_all_reduce_backend(value)`。

| 规则 | 实际行为 |
|---|---|
| 优先级 | 官方解析后的 `disable_custom_all_reduce=True` 强制 `off`；否则保持显式后端；HCU上 `auto` 且 legacy `SGLANG_USE_AITER_AR=1` 按DAS提升为 `aiter` |
| 生效阶段 | 每个 worker 的官方 distributed bootstrap 先设置原有 flags，再将插件解析结果交给组工厂；一个进程对应一个活动 engine 配置 |
| 组覆盖 | world组始终 `off`；model-parallel组默认取解析结果；显式组级参数优先，不修改其他组成员定义 |
| strict-Fabric | `aiter` + `AITER_AR_TRANSPORT=fabric` 时构造异常原样抛出，disabled communicator 明确拒绝；不静默回落成 RCCL |
| QuickAllReduce | 保留DAS的独立 `SGLANG_USE_QUICK_CUSTOM_ALLREDUCE` 门控；Fabric/auto transport 不并建 IPC QuickAllReduce |
| 原配方别名 | `--nsa-prefill-backend` / `--nsa-decode-backend` 使用原 deprecated alias action，写入当前 DSA 字段，未指定时不覆盖 canonical 默认值 |

后端初始化日志记录 requested/selected transport、disabled、ranks与world size。参数解析通过不代表 communicator 初始化或模型正确；IPC、Fabric、Graph及各组拓扑分别验收，见[开发记录](hcu-sglang-development.md)。

## 5. 变更与排障记录

每次配置改动同步默认值说明、支持范围、测试与启动日志示例。发生冲突时先列出“原始值 → 解析值 → 最终值 → 实际分支命中”，再修改实现。验证模板见 [validation-record](../templates/validation-record.md)，详细状态约束见开发 Skill 的 [runtime-and-env](../skills/hcu-plugin-dev/references/runtime-and-env.md)。
