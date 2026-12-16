# PanoAgent v3：隐去答案的跨来源核对

v3 和 v2 并列存在，没有改动 v2 的任何文件。媒体预处理、调用客户端、缓存、打分器都直接复用 v2。

## 每条新闻做什么

| 步骤 | 输入 | 输出 |
|---|---|---|
| 1. 单次调用 | 全部模态（与 v2 完全相同，缓存可复用） | P(fake) |
| 2. 提问 | 只有标题和正文 | 主要说法；最多 6 个问题，每个问题的答案被单独保存、不出现在问题里 |
| 3. 各来源独立回答 | 只有该来源自己和问题 | 主要内容；每个问题的回答（或"没有提到"）；该媒体自身是否伪造 |
| 4. 比对 | 只有文字：保存的答案和各来源的回答 | 每个回答是 相同 / 不同 / 不清楚；各来源是否和主要说法是同一件事 |
| 5. 打分 | 下面的特征 | P(fake)、定位 |

- 回答问题的来源：图片、音频、视频；正文也会回答"来自标题"的问题（用来查标题和正文对不上）。
- 没有可核对内容的样本（纯文本且没有标题）只做第 1 步。
- 每条 3 到 5 次调用，其中带媒体的调用是"每个媒体来源一次"。

## 特征

- `single_p_fake`：单次调用概率。
- `n_contradiction`、`any_contradiction`：回答了且和文字里的说法不同。
- `frac_main_unsupported`：主要说法在所有本应提到它的来源（正文、音频、视频）里都没有出现。细节"没有提到"不计分，图片"没有提到"也不计分。
- `frac_event_mismatch`：来源讲的不是同一件事。
- `n_confirmed`：回答了且相同。
- `any_manipulated`、`frac_integrity_uncertain`：媒体自身的完整性判断。

定位直接来自这些发现：伪造指向单个媒体；矛盾指向一对来源（它本身不能说明哪一方被改）。

## 怎么跑

只能在调参集或新样本上跑，代码会拒绝最终测试集。

```bash
# 1. 挑预实验样本：指定假样本块，自动带上对应的真样本，再加 100 条其他真样本
python -m panoagent_v3.cli pilot --split splits/half_eval_seed42.json --partition train \
    --fake-blocks 1201 1576 1876 --other-reals 100 --output splits/v3_pilot.json

# 2. 提取（--repeat-single 4 同时跑"同调用次数的重复单次调用"基线）
python -m panoagent_v3.cli extract --dataset <数据集目录> --split splits/v3_pilot.json --partition pilot \
    --repeat-single 4 --output runs/v3_pilot_features.jsonl

# 3. 打分
python -m panoagent_v3.cli score --dataset <数据集目录> --features runs/v3_pilot_features.jsonl \
    --output-dir runs/v3_pilot_score
```

- 块的编号见 `splits/manipulation_blocks_20261212.csv`。1201 是配文换事实，1576 是换标题，1876 是纯图片；0226 和 0676 是插入句子。
- 唯一的消融：第 2 步加 `--mode direct --output runs/v3_pilot_direct.jsonl`，问题直接写出事实而不隐去。
- `score --with-modality` 会给所有系统同时加模态组合特征，不会只加给一方。

## 打分输出看什么

1. 三个系统的 Balanced Acc. 和置信区间：v3、单次调用、重复单次调用取平均。
2. 按假样本块：假样本检出数，以及对应真样本的判对数。
3. 定位：v3 判为假的样本里，起主要作用的发现是否涉及被改的来源。

## 还没有验证的事

代码只用模拟的模型回复测过流程和计算（`python -m pytest tests_v3`），没有用真实模型跑过。下面这些只有跑了才知道：

- 模型回答隐去答案的问题时，会不会在应该答"没有提到"时编造答案。
- 真样本上"主要说法无对应"的误报率。
- 完整性判断从成对调用改为单来源调用后，效果是否保留。
- 提问步骤生成的问题是否真的不泄露答案。建议先跑 10 条，人工看一遍 `qa.questions`。
