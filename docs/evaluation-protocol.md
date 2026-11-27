# 独立评测协议

## 先证明迁移，再验证泛化

1. 在本项目回放旧 54 条，要求逐题指标、候选顺序和入选对象顺序一致。
2. 在开发集完成模型、类型约束、重排和分块方案选择；开发集结果不叫独立准确率。
3. 人工审核新 sealed 40 与 hard-negative 20。查看 `datasets show` 导出的 case，再用 `object` 直接核查教材证据。
4. 查看任何新结果之前，固定 gold、语料、代码、配置与允许比较的 profile。
5. 按预注册方案执行比较；根据本批结果调参后，这批就不再是独立测试集。

当前构建不会自动审题、批量批准或运行这 60 条。

## 人工审核与冻结

```powershell
uv run --locked smr datasets show --dataset <DATASET_ID> --output outputs/review.json
uv run --locked smr object --id <GOLD_OBJECT_ID> --output outputs/gold-evidence.json
uv run --locked smr datasets review --case <CASE_ID> --status approved --note "人工核查后的实际意见" --human-confirmed
```

必须由用户对每题做真实审核。该命令的确认标记是操作门槛，不会神奇地证明审核质量，不能让 AI 批量自批。

选择最终配置后冻结，例如准备线上 v3 与语义 baseline 的比较：

```powershell
uv run --locked smr --config config/independent.yaml datasets freeze --dataset <DATASET_ID> --profiles v3 semantic_only
```

冻结会产生 `data/evidence/dataset-freezes/<DATASET_ID>.json`，绑定：

- 全量 case 的当前 gold 与审核意见；
- 实际语料内容和向量；
- 本项目代码内容 SHA-256；
- 去除凭证与路径后的行为配置；
- 允许运行的 profile。

数据库约束阻止 frozen 金标改写。评测时再次校验上述内容；修改代码、gold、语料或行为配置会被拒绝。
如果确实需要修改方案，应明确建立新的实验/数据版本，而不是回填旧冻结凭证。

## 预热与正式运行

先配置新项目自己的 `.env`。使用历史 recorded selector 的模式不能用于独立评测。

```powershell
uv run --locked smr --config config/independent.yaml prewarm --dataset <DATASET_ID> --max-queries 200 --output outputs/prewarm-001.json
uv run --locked smr --config config/independent.yaml evaluate --dataset <DATASET_ID> --profile v3 --output outputs/independent-v3-001
uv run --locked smr --config config/independent.yaml evaluate --dataset <DATASET_ID> --profile semantic_only --output outputs/independent-semantic-001
```

`prewarm` 同样受审核与冻结门禁控制。它是明确的额外阶段，不能藏进暖评测，也不能偷偷对 pending 问题提前调用模型。
若要评测冷请求，不预热，并独立报告 cold 样本的 cache miss 与请求时间。
在线重试级 HTTP 调用次数没有被完整插桩时，报告不得从 query 数量猜造精确 API 调用次数。

## 手工新增评测集

`datasets import --file <YAML_OR_JSON> --name <NEW_NAME> --split development|sealed` 接受根列表或 `cases:` 列表。
每题需要 `book_id`、`user_message`、`authoring_notes`，以及在本书中真实存在的对象和证据 ID。
导入后全部为 pending，禁止通过文件传入 approved；重复名字不覆盖已有数据。

Top-1/Top-2 是对象排序指标，Primary 上下文精度另报；不要将 candidate hit、oracle 并集、对象 precision 与数学答案正确率混用。
