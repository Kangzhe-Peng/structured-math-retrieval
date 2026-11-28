# structured-math-retrieval

数学教材结构化检索与可审计评测工具。**CLI + `.env` / YAML**，Streamlit 留作后续可选展示层。

项目从 MathStudyAgent 的已封存检索子系统中独立提取，不依赖旧项目启动，不包含教学 Agent、学习会话、订阅鉴权或 Web 服务。

## 关注的问题

- 数学陈述、证明及其来源如何保持可追溯，而不是把所有向量切片都称为“逻辑完整对象”。
- 词法、语义、对象类型约束和按需重排分别起了什么作用。
- 结果能否按固定语料、固定金标和清晰的缓存/API 条件重新检查。

数据流：

```text
PDF / MinerU 输出
    → 文档块、章节、数学对象及证明关联
    → FTS5 / 向量索引 / 版本 manifest
    → 查询规划、多路候选、对象聚合
    → 类型约束、确定性排序、可选条件重排
    → Primary 与原始教材证据
    → 逐题指标、候选 trace、实验回执
```

**不生成数学教学答案，也不声称已经证明学习效果。**

## 安装与快速检查

Python 3.12，Windows PowerShell：

```powershell
cd D:\structured-math-retrieval
uv sync --locked
uv run --locked smr --help
uv run --locked smr config
uv run --locked smr status
uv run --locked smr verify --strict
```

本机已经导入 3 本教材及历史检索证据。完整语料、数据库和实验输出仅保存在本机，不进入 Git。
新克隆的仓库不自动获得这些私有资产；无私有数据也可运行下面的原创小样例。

## 不需要密钥的最小演示

```powershell
$book = (uv run --locked smr --data-dir data/demo ingest --title "Synthetic sequence demo" --parsed-dir examples/mineru_demo | ConvertFrom-Json).book_id
uv run --locked smr --data-dir data/demo search --book $book --profile lexical --query "Theorem 1.1"
uv run --locked smr --data-dir data/demo objects --book $book --limit 10
```

`lexical` 是确定性纯词法检索，不调用模型，**不是历史 AI+FTS 基线**。

## 本机完整语料

| 教材 | 页数 | 文档块 | 向量切片 | active 数学对象 |
|---|---:|---:|---:|---:|
| 实分析讲义 | 122 | 1,750 | 1,752 | 249 |
| GTM 259 | 500 | 7,406 | 7,431 | 651 |
| Durrett | 440 | 7,236 | 7,237 | 1,212 |
| 合计 | 1,062 | 16,392 | 16,420 | 2,112 |

16,420 是索引切片数，包含段落、公式、标题等。数学对象通过块引用组织陈述、证明和正文，检索后按需回填证据。
对象注册表同时保留历史 inactive 记录，不能将全表数量当作 active 对象数。

迁移采用 19 个检索业务表及 FTS5，不复制个人会话、教学记录或 Codex/Tutor 数据表。
发现的 23 条历史孤立小节在 `data/evidence/source-orphan-sections.json` 原样保留；未伪造父章节，旧库未改。

## 历史结果复现与开发消融

每次输出路径必须是新的，不能覆盖已有结果或写进封存目录。

```powershell
uv run --locked smr replay --output outputs/replay-001
uv run --locked smr ablate --output outputs/ablation-001
uv run --locked smr report --input outputs/ablation-001/summary.json --output outputs/ablation-001/report.md
```

`replay` 不是照抄汇总 JSON：它在新项目的检索实现上读取固定向量，回放 3 次历史 selector 评分，
逐题比较全部指标、候选排序和入选对象排序。网络被禁止，向量缺失、评分身份不符或排序变化均会失败。

历史开发集为实分析 37 条 + GTM 259 17 条，54 条均已用于调参：

| 开发集实验臂 | Top-1 | Top-2 | 对象级 Context Precision |
|---|---:|---:|---:|
| 完整 v3、历史 selector 评分回放 | 88.89% | 94.44% | 87.96% |
| 去掉 selector | 85.19% | 90.74% | 84.26% |
| 再去掉显式对象类型约束 | 77.78% | 87.04% | 76.85% |

这些是**开发集、固定向量、历史评分回放**，不是新的在线 API 结果或独立泛化证明。
历史纯 FTS5 分块对照没有观察到块边界优势，该负向结果见 `docs/evidence-boundaries.md`。
完整的重新 embedding 语义分块对照尚未完成，不能据目前结果把收益全部归因于分块。

## 在线检索与索引

复制 `.env.example` 为 `.env`，自行填写密钥；原项目的 `.env` 不会被自动读取或复制。

```powershell
Copy-Item .env.example .env
# 在 .env 中填写 SILICONFLOW_API_KEY；AI+FTS 规划还需要 LLM_API_KEY。
uv run --locked smr --config config/online.yaml search --book <BOOK_ID> --query "你的问题"
uv run --locked smr --online index --book <BOOK_ID> --embedding
```

在线模式可能产生模型 API 费用。默认 `network_mode: offline`，陌生问题没有缓存向量时会明确失败，不伪造向量或把降级结果冒充语义命中。
可以使用 `--profile lexical` 做无密钥词法检索。

PDF 导入默认需要用户自行配置隔离的 MinerU 解释器及模型；项目不自动下载大模型。
已有 MinerU 输出目录不需要运行解析器即可导入。`--parser pymupdf` 仅提供机械解析基线，不等同于 MinerU 结构质量。

```powershell
uv run --locked smr ingest --title "My textbook" --parsed-dir <MINERU_OUTPUT_DIR>
uv run --locked smr ingest --title "My textbook" --pdf <BOOK_PDF> --parser mineru
```

## 金标与独立验证

```powershell
uv run --locked smr datasets list
uv run --locked smr datasets show --dataset <DATASET_ID> --output outputs/gold-for-human-review.json
uv run --locked smr object --id <OBJECT_ID> --output outputs/object-evidence.json
```

`object` 直接展示教材块，不执行检索，便于人工核对 gold、证明和页码。

- `datasets import` 将手工 JSON/YAML 题目导入为 pending，不能通过文件自批 approved。
- `datasets review` 要求显式 `--human-confirmed` 和非空审核意见。
- `datasets freeze` 只允许全量批准、尚无运行的 sealed 数据集，并锁定 gold、代码、配置、语料和允许的 profile。
- `evaluate` 和 `prewarm` 都检查冻结门禁；待审核队列不能提前运行。

新的 40 条 sealed + 20 条 hard-negative 目前仍为 pending、0 runs。历史已经暴露的 Durrett 集不能再当新 holdout。
具体操作与实验边界见 [独立评测协议](docs/evaluation-protocol.md)。

## 配置与产物

优先级：**CLI > 环境变量 > `.env` > YAML > 默认值**。
相对配置路径以项目为基准；`SMR_DATA_DIR` 等可覆盖 YAML。`smr config` 不输出密钥。

```text
src/structured_math_retrieval/   独立核心、CLI、迁移与评测
config/                        离线、在线、独立评测配置
examples/                      可分发的原创小样例
provenance/                     来源与构建验证回执（不含完整教材）
docs/                          指标口径、独立评测与提取边界
data/                          本地数据库、教材、向量与私有 gold，Git 忽略
outputs/                       逐次运行的报告、trace 与回放数据库，Git 忽略
```

从封存恢复到其他机器时，使用显式来源参数导入；旧项目只在**导入时**作为数据来源，不是新项目的运行依赖。

```powershell
uv run --locked smr import-evidence --source <SEALED_DERIVATIVE_DIR> --source-artifacts <RAW_FREEZE_DIR>/payload/data --expected-manifest <TRUSTED_SHA256>
```

## 开发检查

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/check.ps1
```

不包含 Streamlit 服务，因此没有 Web 部署步骤。原项目与封存不因本项目构建而被修改。
第三方运行库文档：Pydantic Settings、PyYAML、SQLAlchemy asyncio、uv；依赖版本以 `uv.lock` 为准。

## 作者与版权

- 作者：**Kangzhe Peng**。
- 版权：**Copyright (c) 2026 Kangzhe Peng**。
- GitHub 主页：[Kangzhe-Peng](https://github.com/Kangzhe-Peng)。

本项目尚未指定开源许可证；详见 [COPYRIGHT](COPYRIGHT)。
第三方材料的作者、版权与许可声明保持不变。
