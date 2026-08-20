from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from os import PathLike
from pathlib import Path
import json

import regex


# GPT-2 使用的预分词正则
GPT2_PRETOKEN_PATTERN = regex.compile(
    r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
)

# 预先创建 256 个单字节对象，避免反复创建
BYTE_TOKENS: tuple[bytes, ...] = tuple(bytes([i]) for i in range(256))

Pair = tuple[bytes, bytes]
TokenSequence = tuple[bytes, ...]


class Tokenizer:
    """使用给定词表和 merge 规则进行字节级 BPE 编解码。

    目前这个类只提供结构和公共数据。编码、解码以及从文件加载的核心逻辑
    留作 TODO，便于逐项实现并通过 ``tests/test_tokenizer.py``。
    """

    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
    ) -> None:
        """创建一个 BPE tokenizer。

        Args:
            vocab: token ID 到 token 字节串的映射。
            merges: 按训练顺序排列的 BPE merge 规则。
            special_tokens: 编码时必须保持为单个 token 的特殊字符串。
        """
        self.vocab = dict(vocab)
        self.merges = list(merges)
        self.special_tokens = list(special_tokens or [])

        if any(not isinstance(token_id, int) for token_id in self.vocab):
            raise TypeError("vocab 的 key 必须是 int")
        if any(not isinstance(token, bytes) for token in self.vocab.values()):
            raise TypeError("vocab 的 value 必须是 bytes")
        if any(not isinstance(token, str) for token in self.special_tokens):
            raise TypeError("special_tokens 中的每个元素都必须是 str")
        if any(token == "" for token in self.special_tokens):
            raise ValueError("special_tokens 不能包含空字符串")

        # 编码时通过字节串查询 token ID。
        self.token_to_id: dict[bytes, int] = {
            token: token_id for token_id, token in self.vocab.items()
        }

        # merge 在列表中的位置就是其优先级；数字越小，优先级越高。
        self.merge_ranks: dict[Pair, int] = {
            pair: rank for rank, pair in enumerate(self.merges)
        }

        # 后续处理 special token 时可以直接使用这张映射。
        self.special_token_to_id: dict[str, int] = {}
        for special_token in self.special_tokens:
            token_bytes = special_token.encode("utf-8")
            if token_bytes not in self.token_to_id:
                raise ValueError(f"特殊 token 不在 vocab 中：{special_token!r}")
            self.special_token_to_id[special_token] = self.token_to_id[token_bytes]

        # 长 token 优先，避免重叠 special token 被较短的前缀抢先匹配。
        unique_special_tokens = sorted(
            set(self.special_tokens),
            key=len,
            reverse=True,
        )
        self.special_token_pattern: regex.Pattern | None = (
            regex.compile("|".join(regex.escape(token) for token in unique_special_tokens))
            if unique_special_tokens
            else None
        )

    @classmethod
    def from_files(
        cls,
        vocab_filepath: str | PathLike[str],
        merges_filepath: str | PathLike[str],
        special_tokens: list[str] | None = None,
    ) -> Tokenizer:
        """从序列化的 vocab 和 merges 文件创建 tokenizer。

        TODO:
            1. 读取 vocab 文件并恢复 ``dict[int, bytes]``。
            2. 读取 merges 文件并恢复 ``list[tuple[bytes, bytes]]``。
            3. 调用 ``cls(vocab, merges, special_tokens)``。

        文件格式要与你保存训练结果时采用的格式保持一致。
        """
        with Path(vocab_filepath).open(encoding="utf-8") as f:
            raw_vocab = json.load(f)
        vocab = {int(token_id): bytes.fromhex(token) for token_id, token in raw_vocab.items()}
        merges: list[Pair] = []
        with Path(merges_filepath).open(encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split(" ")
                if len(parts) == 2:
                    merges.append((bytes.fromhex(parts[0]), bytes.fromhex(parts[1])))
        return cls(vocab, merges, special_tokens)

    def _encode_pretoken(self, pretoken: bytes) -> list[int]:
        """对一个已经预分词并转为 UTF-8 bytes 的片段执行 BPE。

        TODO:
            1. 将 ``pretoken`` 拆成单字节 token 序列。
            2. 按 ``self.merge_ranks`` 反复应用当前优先级最高的 merge。
            3. 使用 ``self.token_to_id`` 将最终字节 token 转成 ID。

        这个私有方法不是作业强制接口，只是为了让 ``encode`` 更清晰。
        """
        sequence: TokenSequence = tuple(BYTE_TOKENS[value] for value in pretoken)
        while len(sequence) > 1:
            candidates = [(self.merge_ranks[pair], pair) for pair in zip(sequence, sequence[1:]) if pair in self.merge_ranks]
            if not candidates:
                break
            _, pair = min(candidates, key=lambda item: item[0])
            sequence = _merge_pair_in_sequence(sequence, pair, pair[0] + pair[1])
        try:
            return [self.token_to_id[token] for token in sequence]
        except KeyError as exc:
            raise ValueError("BPE 结果中存在不在词表内的 token") from exc

    def encode(self, text: str) -> list[int]:
        """把文本编码成 token ID 列表。

        TODO:
            1. 找出并保留 special token，重叠时优先匹配较长者。
            2. 对普通文本使用 ``GPT2_PRETOKEN_PATTERN`` 预分词。
            3. 将每个 pretoken 编码为 UTF-8 bytes。
            4. 调用 ``_encode_pretoken`` 执行 BPE。
            5. special token 直接转换为对应的单个 ID。
        """
        if not isinstance(text, str):
            raise TypeError("text 必须是 str")
        ids: list[int] = []
        if self.special_token_pattern is None:
            pieces = [(False, text)]
        else:
            pieces = []
            end = 0
            for match in self.special_token_pattern.finditer(text):
                if match.start() > end:
                    pieces.append((False, text[end:match.start()]))
                pieces.append((True, match.group(0)))
                end = match.end()
            if end < len(text):
                pieces.append((False, text[end:]))
        for is_special, piece in pieces:
            if is_special:
                ids.append(self.special_token_to_id[piece])
            else:
                for match in GPT2_PRETOKEN_PATTERN.finditer(piece):
                    ids.extend(self._encode_pretoken(match.group(0).encode("utf-8")))
        return ids

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        """逐段编码字符串 iterable，并逐个产生 token ID。

        TODO:
            对 iterable 中的每个字符串调用 ``encode``，再逐个 yield ID。
            不要先把整个 iterable 拼接或转换为列表，否则无法通过内存测试。

        测试中的文件对象按行迭代，因此每个元素天然是完整的一行；逐元素编码
        不会丢失换行符。
        """
        for text in iterable:
            yield from self.encode(text)

    def decode(self, ids: list[int]) -> str:
        """将 token ID 序列还原为字符串。

        TODO:
            1. 按顺序从 ``self.vocab`` 取得每个 ID 对应的 bytes。
            2. 拼接所有 bytes。
            3. 使用 UTF-8 解码，并按题目要求处理非法 UTF-8 字节。
        """
        try:
            data = b"".join(self.vocab[token_id] for token_id in ids)
        except KeyError as exc:
            raise ValueError(f"未知 token id: {exc.args[0]}") from exc
        return data.decode("utf-8", errors="replace")


def initialize_vocab(special_tokens: list[str]) -> dict[int, bytes]:
    """
    初始化字节级 BPE 词表。

    0～255：
        分别对应 256 种单字节值。

    256 以后：
        按照 special_tokens 的传入顺序追加特殊 token。
    """
    vocab: dict[int, bytes] = {
        token_id: BYTE_TOKENS[token_id]
        for token_id in range(256)
    }

    for special_token in special_tokens:
        vocab[len(vocab)] = special_token.encode("utf-8")

    return vocab


def _iter_text_without_special_tokens(
    text: str,
    special_tokens: list[str],
):
    """
    按特殊 token 切分文本，只返回普通文本片段。

    特殊 token 本身不会进入预分词统计；
    不同片段之间也不会发生 BPE 合并。
    """
    if not special_tokens:
        yield text
        return

    if any(token == "" for token in special_tokens):
        raise ValueError("special_tokens 不能包含空字符串")

    # 去重仅用于构造切分正则。
    # 初始化词表时仍然严格按原列表顺序追加。
    unique_special_tokens = list(dict.fromkeys(special_tokens))

    # 较长的特殊 token 放在前面，避免前缀重叠时先匹配短 token。
    unique_special_tokens.sort(key=len, reverse=True)

    special_pattern = regex.compile(
        "|".join(regex.escape(token) for token in unique_special_tokens)
    )

    previous_end = 0

    for match in special_pattern.finditer(text):
        if previous_end < match.start():
            yield text[previous_end : match.start()]

        previous_end = match.end()

    if previous_end < len(text):
        yield text[previous_end:]


def _count_pretokens(
    input_path: str | PathLike[str],
    special_tokens: list[str],
) -> Counter[bytes]:
    """
    读取训练文本，执行 GPT-2 风格预分词。

    返回：
        UTF-8 字节串 -> 出现次数
    """
    text = Path(input_path).read_text(encoding="utf-8")

    pretoken_counts: Counter[bytes] = Counter()

    for ordinary_text in _iter_text_without_special_tokens(
        text,
        special_tokens,
    ):
        pretoken_counts.update(
            match.group(0).encode("utf-8")
            for match in GPT2_PRETOKEN_PATTERN.finditer(ordinary_text)
        )

    return pretoken_counts


def _count_pairs(sequence: TokenSequence) -> Counter[Pair]:
    """
    统计一个 token 序列中的相邻 token 对。

    同一个 pair 在一个序列中可能出现多次，因此使用 Counter。
    """
    return Counter(zip(sequence, sequence[1:]))


def _merge_pair_in_sequence(
    sequence: TokenSequence,
    pair: Pair,
    merged_token: bytes,
) -> TokenSequence:
    """
    从左到右合并 sequence 中所有互不重叠的指定 pair。
    """
    left, right = pair
    result: list[bytes] = []

    index = 0

    while index < len(sequence):
        if (
            index + 1 < len(sequence)
            and sequence[index] == left
            and sequence[index + 1] == right
        ):
            result.append(merged_token)
            index += 2
        else:
            result.append(sequence[index])
            index += 1

    return tuple(result)


def train_bpe(
    input_path: str | PathLike[str],
    vocab_size: int,
    special_tokens: list[str],
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """
    训练字节级 BPE 分词器。

    参数：
        input_path:
            训练文本文件路径。

        vocab_size:
            最终词表的最大规模。
            包含 256 个基础字节、特殊 token 和 merge 产生的 token。

        special_tokens:
            特殊 token 字符串列表。
            特殊 token 会加入词表，但不会参与合并频次统计，
            同时作为硬分割边界。

    返回：
        vocab:
            token ID -> token 字节串。

        merges:
            按训练顺序排列的 BPE 合并规则。
    """
    if isinstance(vocab_size, bool) or not isinstance(vocab_size, int):
        raise TypeError("vocab_size 必须是整数")

    if vocab_size <= 0:
        raise ValueError("vocab_size 必须是正整数")

    if not isinstance(special_tokens, list):
        raise TypeError("special_tokens 必须是 list[str]")

    if not all(isinstance(token, str) for token in special_tokens):
        raise TypeError("special_tokens 中的每个元素都必须是 str")

    minimum_vocab_size = 256 + len(special_tokens)

    if vocab_size < minimum_vocab_size:
        raise ValueError(
            f"vocab_size 至少应为 {minimum_vocab_size}，"
            "因为词表必须容纳 256 个基础字节和全部特殊 token"
        )

    vocab = initialize_vocab(special_tokens)
    merges: list[Pair] = []

    # 每个预分词片段及其在语料中的出现次数
    pretoken_counts = _count_pretokens(
        input_path=input_path,
        special_tokens=special_tokens,
    )

    # 每个预分词片段当前的 BPE 表示
    sequences: list[TokenSequence] = []

    # sequences[i] 在语料中的出现次数
    frequencies: list[int] = []

    for pretoken, frequency in pretoken_counts.items():
        sequence = tuple(BYTE_TOKENS[byte_value] for byte_value in pretoken)

        sequences.append(sequence)
        frequencies.append(frequency)

    # 全局 pair 频次
    pair_counts: Counter[Pair] = Counter()

    # pair -> 包含该 pair 的 sequence 编号
    #
    # 这样每轮 merge 时只更新受影响的预分词片段，
    # 不需要重新扫描全部语料。
    pair_to_sequence_ids: defaultdict[Pair, set[int]] = defaultdict(set)

    for sequence_id, sequence in enumerate(sequences):
        local_pair_counts = _count_pairs(sequence)
        frequency = frequencies[sequence_id]

        for pair, local_count in local_pair_counts.items():
            pair_counts[pair] += local_count * frequency
            pair_to_sequence_ids[pair].add(sequence_id)

    while len(vocab) < vocab_size and pair_counts:
        # 先选择频次最大的 pair。
        #
        # 频次相同时，选择字节对字典序更大的 pair，
        # 以匹配作业参考实现的确定性 tie-breaking。
        best_pair = max(
            pair_counts,
            key=lambda pair: (pair_counts[pair], pair),
        )

        left_token, right_token = best_pair
        merged_token = left_token + right_token

        # 新 token ID 必须从当前词表长度开始，
        # 不能固定写成 256 或 257。
        new_token_id = len(vocab)
        vocab[new_token_id] = merged_token

        merges.append(best_pair)

        affected_sequence_ids = list(
            pair_to_sequence_ids.get(best_pair, ())
        )

        for sequence_id in affected_sequence_ids:
            old_sequence = sequences[sequence_id]
            frequency = frequencies[sequence_id]

            old_local_counts = _count_pairs(old_sequence)

            new_sequence = _merge_pair_in_sequence(
                sequence=old_sequence,
                pair=best_pair,
                merged_token=merged_token,
            )

            new_local_counts = _count_pairs(new_sequence)
            sequences[sequence_id] = new_sequence

            # 更新全局 pair 频次。
            all_changed_pairs = (
                old_local_counts.keys() | new_local_counts.keys()
            )

            for pair in all_changed_pairs:
                old_count = old_local_counts.get(pair, 0)
                new_count = new_local_counts.get(pair, 0)

                count_change = (new_count - old_count) * frequency

                if count_change == 0:
                    continue

                updated_count = pair_counts.get(pair, 0) + count_change

                if updated_count < 0:
                    raise RuntimeError("BPE pair 频次更新出现负数")

                if updated_count == 0:
                    pair_counts.pop(pair, None)
                else:
                    pair_counts[pair] = updated_count

            old_pairs = set(old_local_counts)
            new_pairs = set(new_local_counts)

            # 此 sequence 不再包含的 pair
            for pair in old_pairs - new_pairs:
                sequence_ids = pair_to_sequence_ids.get(pair)

                if sequence_ids is None:
                    continue

                sequence_ids.discard(sequence_id)

                if not sequence_ids:
                    pair_to_sequence_ids.pop(pair, None)

            # 此 sequence 新产生的 pair
            for pair in new_pairs - old_pairs:
                pair_to_sequence_ids[pair].add(sequence_id)

    return vocab, merges
