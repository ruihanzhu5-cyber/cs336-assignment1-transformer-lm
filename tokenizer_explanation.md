# `tokenizer.py` 模块与函数说明

## 整体定位

当前的 `tokenizer.py` 实现的不是完整的 Tokenizer，而是一个高效的字节级 BPE 训练器。它负责从训练语料中学习：

- `vocab`：token ID 到 token 字节串的映射
- `merges`：BPE 合并规则及其先后顺序

完整流程如下：

```text
读取语料
  ↓
按特殊 token 切分
  ↓
GPT-2 正则预分词
  ↓
把每个 pretoken 拆成字节
  ↓
统计相邻 token pair 的频率
  ↓
反复合并频率最高的 pair
  ↓
生成 vocab 和 merges
```

## 1. 基础定义模块

### 导入

```python
from collections import Counter, defaultdict
from os import PathLike
from pathlib import Path

import regex
```

主要用途：

- `Counter`：统计 pretoken 和 token pair 的出现次数
- `defaultdict`：建立 pair 到相关序列的倒排索引
- `Path`：读取训练文件
- `regex`：支持 `\p{L}`、`\p{N}` 等 Unicode 字符类别

这里必须使用第三方 `regex`，因为 Python 内置的 `re` 不支持 `\p{L}` 这种写法。

### `GPT2_PRETOKEN_PATTERN`

```python
GPT2_PRETOKEN_PATTERN = regex.compile(
    r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
)
```

这是 GPT-2 使用的预分词正则表达式。BPE 不直接在整篇文章上随意合并，而是先把文本切成较小的 pretoken。

例如：

```text
Hello, how are you?
```

大致会切成：

```python
["Hello", ",", " how", " are", " you", "?"]
```

正则各部分含义：

- `'(?:[sdmt]|ll|ve|re)`：匹配英语缩写，如 `'s`、`'ll`、`'re`
- ` ?\p{L}+`：匹配字母，可包含一个前导空格
- ` ?\p{N}+`：匹配数字，可包含一个前导空格
- ` ?[^\s\p{L}\p{N}]+`：匹配标点符号
- `\s+(?!\S)`：匹配位于末尾附近的空白
- `\s+`：匹配其他空白

允许前导空格非常重要。它使 `"hello"` 和 `" hello"` 成为不同 token，这与 GPT-2 的行为一致。

### `BYTE_TOKENS`

```python
BYTE_TOKENS = tuple(bytes([i]) for i in range(256))
```

它预先创建全部 256 种单字节 token：

```python
BYTE_TOKENS[65] == b"A"
BYTE_TOKENS[97] == b"a"
BYTE_TOKENS[255] == b"\xff"
```

UTF-8 文本最终都能表示成字节序列，所以只要初始词表包含这 256 个字节，就能表示任何 UTF-8 文本。提前创建这些对象也避免了训练中反复构造单字节对象。

### 类型别名

```python
Pair = tuple[bytes, bytes]
TokenSequence = tuple[bytes, ...]
```

- `Pair`：一对相邻 token
- `TokenSequence`：一个 pretoken 当前的 BPE 表示

例如：

```python
pair = (b"h", b"e")
sequence = (b"h", b"e", b"l", b"l", b"o")
```

## 2. 词表初始化模块

### `initialize_vocab`

```python
def initialize_vocab(special_tokens: list[str]) -> dict[int, bytes]:
```

作用是创建初始词表。首先加入 256 个基础字节：

```python
vocab = {
    0: b"\x00",
    1: b"\x01",
    # ...
    65: b"A",
    # ...
    255: b"\xff",
}
```

然后添加特殊 token：

```python
for special_token in special_tokens:
    vocab[len(vocab)] = special_token.encode("utf-8")
```

假如：

```python
special_tokens = ["<|endoftext|>"]
```

那么：

```python
vocab[256] = b"<|endoftext|>"
```

之后通过 BPE merge 生成的新 token 会继续使用 257、258 等 ID。

## 3. 特殊 token 处理模块

### `_iter_text_without_special_tokens`

```python
def _iter_text_without_special_tokens(text, special_tokens):
```

它将文本按照特殊 token 切开，并且只返回普通文本部分。

例如：

```text
Hello<|endoftext|>world
```

会产生：

```python
"Hello"
"world"
```

特殊 token 本身不会被返回，也不会参与 BPE pair 频率统计。特殊 token 必须是不可分割的整体，不能与周围文字发生合并。

没有特殊 token 时，函数直接返回完整文本：

```python
if not special_tokens:
    yield text
    return
```

空字符串不能作为特殊 token，否则它可以匹配文本中的每个位置：

```python
if any(token == "" for token in special_tokens):
    raise ValueError(...)
```

函数还会对用于构造正则的特殊 token 去重，并按照长度从长到短排序：

```python
unique_special_tokens = list(dict.fromkeys(special_tokens))
unique_special_tokens.sort(key=len, reverse=True)
```

长度优先可以正确处理重叠 token。例如：

```python
[
    "<|endoftext|>",
    "<|endoftext|><|endoftext|>",
]
```

较长的双 token 会先被识别。`regex.escape()` 则保证特殊 token 中的 `|` 等字符按照普通字符匹配。

## 4. 预分词统计模块

### `_count_pretokens`

```python
def _count_pretokens(input_path, special_tokens) -> Counter[bytes]:
```

这个函数负责：

1. 读取语料
2. 排除特殊 token
3. 使用 GPT-2 正则预分词
4. 把 pretoken 编码成 UTF-8 字节
5. 统计每种 pretoken 出现多少次

核心代码：

```python
pretoken_counts.update(
    match.group(0).encode("utf-8")
    for match in GPT2_PRETOKEN_PATTERN.finditer(ordinary_text)
)
```

这里统计 UTF-8 字节，而不是 Python 字符。例如中文 `"你"` 会编码成：

```python
"你".encode("utf-8") == b"\xe4\xbd\xa0"
```

这三个字节之后可以通过 BPE merge 逐渐合并为完整字符或更长词组。

## 5. 相邻 pair 统计模块

### `_count_pairs`

```python
def _count_pairs(sequence: TokenSequence) -> Counter[Pair]:
    return Counter(zip(sequence, sequence[1:]))
```

作用是统计一个 token 序列中的相邻 pair。

例如：

```python
sequence = (b"a", b"b", b"a", b"b")
```

结果为：

```python
Counter({
    (b"a", b"b"): 2,
    (b"b", b"a"): 1,
})
```

一个 pair 在同一序列中可以出现多次，所以必须使用 `Counter`，不能只使用集合。

## 6. 单个序列的 merge 模块

### `_merge_pair_in_sequence`

```python
def _merge_pair_in_sequence(sequence, pair, merged_token):
```

它从左到右，把指定 pair 的所有不重叠出现合并起来。

例如：

```python
sequence = (b"a", b"a", b"a")
pair = (b"a", b"a")
merged_token = b"aa"
```

结果是：

```python
(b"aa", b"a")
```

匹配成功后索引向前移动两个位置，从而保证 merge 不重叠；没有匹配时则保留当前 token，并移动一个位置。

## 7. BPE 主训练模块

### `train_bpe`

```python
def train_bpe(
    input_path,
    vocab_size,
    special_tokens,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
```

这是整个文件的主入口，最终返回：

```python
vocab, merges
```

### 7.1 参数验证

代码首先验证 `vocab_size`：

```python
if isinstance(vocab_size, bool) or not isinstance(vocab_size, int):
    raise TypeError(...)
```

这里单独排除 `bool`，因为 Python 中 `bool` 是 `int` 的子类：

```python
isinstance(True, int) == True
```

随后要求 `vocab_size` 为正整数，并检查 `special_tokens` 必须是 `list[str]`。

最小词表大小为：

```python
minimum_vocab_size = 256 + len(special_tokens)
```

因为词表必须至少容纳 256 个基础字节和所有特殊 token。

### 7.2 初始化训练状态

```python
vocab = initialize_vocab(special_tokens)
merges = []
```

此时：

- `vocab` 包含基础字节和特殊 token
- `merges` 还是空列表

之后每执行一次 BPE 合并，`vocab` 增加一个新 token，`merges` 增加一条合并规则。

### 7.3 将 pretoken 转为初始序列

先取得 pretoken 频率：

```python
pretoken_counts = _count_pretokens(...)
```

然后建立两个平行列表：

```python
sequences
frequencies
```

例如：

```python
pretoken_counts = {
    b"hello": 10,
    b"world": 3,
}
```

会得到类似：

```python
sequences = [
    (b"h", b"e", b"l", b"l", b"o"),
    (b"w", b"o", b"r", b"l", b"d"),
]

frequencies = [10, 3]
```

每种唯一 pretoken 只保存一次，同时单独保存它在语料中的出现频率。这比重复保存相同序列更节省空间和计算。

### 7.4 全局 pair 频率

```python
pair_counts: Counter[Pair]
```

它保存每个 pair 在整个语料中的加权频率。

假如 `b"hello"` 出现 10 次，而 `(b"l", b"l")` 在其中出现一次，那么它对全局频率的贡献是：

```python
1 * 10 = 10
```

对应代码：

```python
pair_counts[pair] += local_count * frequency
```

### 7.5 pair 倒排索引

```python
pair_to_sequence_ids: defaultdict[Pair, set[int]]
```

它记录每个 pair 出现在哪些唯一 pretoken 序列中。例如：

```python
(b"l", b"l") -> {0, 7, 12}
```

当合并 `(b"l", b"l")` 时，只需要更新第 0、7、12 个序列，不需要重新扫描所有 pretoken。这是该实现效率较高的关键。

### 7.6 选择最佳 pair

训练循环持续到词表达到 `vocab_size`，或者已经没有任何 pair 可以合并：

```python
while len(vocab) < vocab_size and pair_counts:
```

选择最佳 pair：

```python
best_pair = max(
    pair_counts,
    key=lambda pair: (pair_counts[pair], pair),
)
```

比较依据是：

1. 优先选择频率更高的 pair
2. 如果频率相同，选择字节字典序更大的 pair

这个 tie-breaking 规则用于和作业参考答案保持完全一致。

### 7.7 创建新 token

```python
left_token, right_token = best_pair
merged_token = left_token + right_token
```

例如：

```python
best_pair = (b"h", b"e")
merged_token = b"he"
```

然后将结果加入词表，并记录 merge 规则：

```python
new_token_id = len(vocab)
vocab[new_token_id] = merged_token
merges.append(best_pair)
```

`merges` 保存合并前的两个 token，`vocab` 保存合并后的 token。

### 7.8 增量更新受影响的序列

通过倒排索引找出包含最佳 pair 的序列：

```python
affected_sequence_ids = list(
    pair_to_sequence_ids.get(best_pair, ())
)
```

对于每个受影响序列：

1. 统计合并前的 pair
2. 执行合并
3. 统计合并后的 pair
4. 计算频率变化
5. 更新全局统计和倒排索引

例如：

```python
旧序列：(b"h", b"e", b"l", b"l", b"o")
合并规则：(b"h", b"e")
新序列：(b"he", b"l", b"l", b"o")
```

旧 pair 包括：

```python
(h, e), (e, l), (l, l), (l, o)
```

新 pair 包括：

```python
(he, l), (l, l), (l, o)
```

因此 `(h, e)` 和 `(e, l)` 消失，`(he, l)` 新增，其他 pair 不变。

### 7.9 更新全局 pair 频率

```python
count_change = (new_count - old_count) * frequency
```

假如某个 pretoken 出现 100 次，合并前某 pair 出现 2 次、合并后出现 1 次，那么全局变化为：

```python
(1 - 2) * 100 = -100
```

新频率为零时就将 pair 删除，避免保留无效数据：

```python
pair_counts.pop(pair, None)
```

代码还检查了负数。正常情况下全局频率不可能为负数，如果出现负数，说明增量更新逻辑存在错误。

### 7.10 更新倒排索引

先比较合并前后存在的 pair：

```python
old_pairs = set(old_local_counts)
new_pairs = set(new_local_counts)
```

对于已经消失的 pair，从索引中移除当前序列：

```python
for pair in old_pairs - new_pairs:
    pair_to_sequence_ids[pair].discard(sequence_id)
```

对于新产生的 pair，将当前序列加入索引：

```python
for pair in new_pairs - old_pairs:
    pair_to_sequence_ids[pair].add(sequence_id)
```

因此下一轮选择 pair 后，倒排索引仍能准确找到所有受影响序列。

### 7.11 返回结果

```python
return vocab, merges
```

最终结果类似：

```python
vocab = {
    0: b"\x00",
    # ...
    255: b"\xff",
    256: b"<|endoftext|>",
    257: b"he",
    258: b"ll",
    259: b"hello",
}

merges = [
    (b"h", b"e"),
    (b"l", b"l"),
    (b"he", b"ll"),
    (b"hell", b"o"),
]
```

`merges` 的顺序非常重要。未来编码文本时，需要根据这个训练顺序确定各个 pair 的优先级。

## 模块总结

| 模块 | 相关内容 | 功能 |
|---|---|---|
| 基础配置 | 正则、`BYTE_TOKENS`、类型别名 | 定义字节级 BPE 的基础数据 |
| 词表初始化 | `initialize_vocab` | 创建基础字节和特殊 token 词表 |
| 文本处理 | `_iter_text_without_special_tokens` | 将特殊 token 作为硬边界 |
| 预分词 | `_count_pretokens` | GPT-2 预分词并统计频率 |
| BPE 操作 | `_count_pairs`、`_merge_pair_in_sequence` | 统计和执行单次 pair 合并 |
| 主训练循环 | `train_bpe` | 反复选择最佳 pair，生成 vocab 和 merges |

这份实现最重要的优化是：它没有在每次 merge 后重新扫描整个语料，而是使用 `pair_to_sequence_ids` 只更新受到当前 merge 影响的 pretoken，因此既能保证结果正确，也能满足作业的速度要求。
