"""Deterministic canonical Huffman coding of signed int16 coefficients.

This changes only entropy representation, never the coefficient values.
The alphabet, code lengths and exact bit count are included in the stream.
"""

from collections import Counter
import heapq
import struct
import numpy as np

HEADER = struct.Struct("<4sQQI")
ENTRY = struct.Struct("<hH")


def _codes(lengths):
    code = 0
    previous = 0
    result = {}
    for symbol, length in sorted(lengths.items(), key=lambda x: (x[1], x[0])):
        if not 1 <= length <= 65535:
            raise ValueError("Invalid Huffman code length")
        code <<= length - previous
        if code >= 1 << length:
            raise ValueError("Oversubscribed Huffman tree")
        result[symbol] = (code, length)
        code += 1
        previous = length
    return result


def huffman_encode(values):
    values = np.asarray(values)
    if values.dtype != np.int16:
        raise TypeError("Huffman input must be int16")
    values = values.reshape(-1)
    counts = Counter(map(int, values))
    heap = [(count, symbol, symbol) for symbol, count in counts.items()]
    heapq.heapify(heap)
    while len(heap) > 1:
        a = heapq.heappop(heap)
        b = heapq.heappop(heap)
        heapq.heappush(heap, (a[0] + b[0], min(a[1], b[1]), (a[2], b[2])))
    lengths = {}
    if heap:
        stack = [(heap[0][2], 0)]
        while stack:
            node, depth = stack.pop()
            if isinstance(node, int):
                lengths[node] = max(depth, 1)
            else:
                stack.extend([(node[0], depth + 1), (node[1], depth + 1)])
    codes = _codes(lengths)
    bit_count = sum(counts[s] * lengths[s] for s in counts)
    output = bytearray(HEADER.pack(b"HUF1", values.size, bit_count, len(lengths)))
    for symbol in sorted(lengths):
        output.extend(ENTRY.pack(symbol, lengths[symbol]))
    accumulator = bits = 0
    for value in values:
        code, width = codes[int(value)]
        accumulator = (accumulator << width) | code
        bits += width
        while bits >= 8:
            bits -= 8
            output.append((accumulator >> bits) & 255)
        accumulator &= (1 << bits) - 1
    if bits:
        output.append(accumulator << (8 - bits))
    return bytes(output)


def huffman_decode(data):
    if len(data) < HEADER.size:
        raise ValueError("Truncated Huffman header")
    magic, count, bit_count, alphabet = HEADER.unpack_from(data)
    if magic != b"HUF1" or alphabet > 65536:
        raise ValueError("Invalid Huffman header")
    offset = HEADER.size + alphabet * ENTRY.size
    if len(data) != offset + (bit_count + 7) // 8:
        raise ValueError("Invalid Huffman stream length")
    if not count:
        if alphabet or bit_count:
            raise ValueError("Invalid empty stream")
        return np.empty(0, dtype=np.int16)
    if not alphabet or count > bit_count:
        raise ValueError("Invalid symbol count")
    lengths = {}
    for i in range(alphabet):
        symbol, width = ENTRY.unpack_from(data, HEADER.size + i * ENTRY.size)
        if symbol in lengths:
            raise ValueError("Duplicate Huffman symbol")
        lengths[symbol] = width
    codes = _codes(lengths)
    # Trie nodes: left child, right child, optional decoded symbol.
    trie = [[-1, -1, None]]
    for symbol, (code, width) in codes.items():
        node = 0
        for shift in range(width - 1, -1, -1):
            if trie[node][2] is not None:
                raise ValueError("Invalid prefix code")
            bit = (code >> shift) & 1
            if trie[node][bit] == -1:
                trie[node][bit] = len(trie)
                trie.append([-1, -1, None])
            node = trie[node][bit]
        if trie[node][2] is not None or trie[node][:2] != [-1, -1]:
            raise ValueError("Invalid prefix code")
        trie[node][2] = symbol
    result = np.empty(count, dtype=np.int16)
    index = node = 0
    for i in range(bit_count):
        bit = (data[offset + i // 8] >> (7 - i % 8)) & 1
        node = trie[node][bit]
        if node < 0:
            raise ValueError("Invalid Huffman code")
        symbol = trie[node][2]
        if symbol is not None:
            if index >= count:
                raise ValueError("Too many decoded symbols")
            result[index] = symbol
            index += 1
            node = 0
    if node or index != count:
        raise ValueError("Incomplete Huffman stream")
    if bit_count % 8 and data[-1] & ((1 << (8 - bit_count % 8)) - 1):
        raise ValueError("Nonzero Huffman padding")
    return result


def rle_encode(values):
    values = np.asarray(values, dtype=np.int16).reshape(-1)
    if not values.size:
        return values.copy()
    pairs = []
    previous, count = int(values[0]), 1
    for value in values[1:]:
        value = int(value)
        if value == previous and count < 255:
            count += 1
        else:
            pairs.extend((count, previous))
            previous, count = value, 1
    pairs.extend((count, previous))
    return np.asarray(pairs, dtype=np.int16)


def rle_decode(values, expected_count):
    values = np.asarray(values, dtype=np.int16).reshape(-1)
    if values.size % 2:
        raise ValueError("Truncated RLE pair")
    counts = values[::2].astype(np.int64)
    if np.any((counts < 1) | (counts > 255)) or int(counts.sum()) != expected_count:
        raise ValueError("Invalid RLE counts")
    return np.repeat(values[1::2], counts)


def encode_coefficients(values, method):
    values = np.asarray(values, dtype=np.int16).reshape(-1)
    raw = values.astype("<i2").tobytes()
    if method == "raw":
        return "raw", raw
    if method == "rle":
        candidate = rle_encode(values).astype("<i2").tobytes()
    elif method == "huffman":
        candidate = huffman_encode(values)
    elif method == "rle_huffman":
        candidate = huffman_encode(rle_encode(values))
    else:
        raise ValueError("Unknown entropy method")
    # Include the Huffman table overhead when deciding whether to fall back.
    return (method, candidate) if len(candidate) < len(raw) else ("raw", raw)


def decode_coefficients(data, method, count):
    if method in {"raw", "rle"}:
        if len(data) % 2:
            raise ValueError("Odd int16 byte length")
        result = np.frombuffer(data, dtype="<i2").astype(np.int16)
        if method == "rle":
            result = rle_decode(result, count)
    elif method in {"huffman", "rle_huffman"}:
        result = huffman_decode(data)
        if method == "rle_huffman":
            result = rle_decode(result, count)
    else:
        raise ValueError("Unknown entropy method")
    if result.size != count:
        raise ValueError("Wrong coefficient count")
    return result
