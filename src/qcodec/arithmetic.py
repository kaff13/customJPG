"""Integer arithmetic coding with 32-bit state and explicit 16-bit CDFs.

Classic E1/E2/E3 renormalization; symbol count and contexts are supplied by
the container. No floating point, adaptive state, EOF symbol, or implicit CDF.
"""

from bisect import bisect_right
import numpy as np

TOTAL = 1 << 16
HALF, QUARTER, THREE_QUARTERS = 1 << 31, 1 << 30, 3 << 30
MASK = (1 << 32) - 1


def checked_cdfs(cdfs):
    cdfs = np.asarray(cdfs)
    if (
        cdfs.ndim != 2
        or not 2 <= cdfs.shape[1] <= TOTAL + 1
        or cdfs.shape[0] < 1
        or cdfs.dtype.kind not in "iu"
        or np.any(cdfs[:, 0] != 0)
        or np.any(cdfs[:, -1] != TOTAL)
        or np.any(cdfs > TOTAL)
    ):
        raise ValueError("Expected integer CDF rows from 0 to 65536")
    values = cdfs.astype(np.int64)
    if np.any(np.diff(values, axis=1) <= 0):
        raise ValueError("Every symbol must have positive integer frequency")
    return values


def checked_contexts(contexts, count, rows):
    contexts = np.asarray(contexts)
    if contexts.ndim != 1 or contexts.size != count or contexts.dtype.kind not in "iu":
        raise ValueError("Expected one integer context per symbol")
    if count and (contexts.min() < 0 or contexts.max() >= rows):
        raise ValueError("Context index outside CDF table")
    return contexts


def arithmetic_encode(symbols, contexts, cdfs):
    table = checked_cdfs(cdfs)
    symbols = np.asarray(symbols)
    if symbols.ndim != 1 or symbols.dtype.kind not in "iu":
        raise ValueError("Expected one-dimensional integer symbols")
    if symbols.size and (symbols.min() < 0 or symbols.max() >= table.shape[1] - 1):
        raise ValueError("Symbol outside CDF alphabet")
    context_list = checked_contexts(contexts, symbols.size, table.shape[0]).tolist()
    table = table.tolist()
    low, high, pending = 0, MASK, 0
    bits = bytearray()
    for symbol, context in zip(symbols.tolist(), context_list):
        cdf = table[context]
        span = high - low + 1
        high = low + (span * cdf[symbol + 1] // TOTAL) - 1
        low += span * cdf[symbol] // TOTAL
        while True:
            if high < HALF:
                bit = 0
            elif low >= HALF:
                bit = 1
                low -= HALF
                high -= HALF
            elif low >= QUARTER and high < THREE_QUARTERS:
                pending += 1
                low -= QUARTER
                high -= QUARTER
                low <<= 1
                high = (high << 1) | 1
                continue
            else:
                break
            bits.append(bit)
            if pending:
                bits.extend(bytes([1 - bit]) * pending)
                pending = 0
            low <<= 1
            high = (high << 1) | 1
    pending += 1
    bit = 0 if low < QUARTER else 1
    bits.append(bit)
    bits.extend(bytes([1 - bit]) * pending)
    bits.extend(b"\0" * 32)  # explicit guard bits; decoder never invents missing input
    return np.packbits(np.frombuffer(bits, dtype=np.uint8), bitorder="big").tobytes(), len(bits)


def arithmetic_decode(payload, bit_count, contexts, cdfs):
    table = checked_cdfs(cdfs)
    context_list = checked_contexts(contexts, np.asarray(contexts).size, table.shape[0]).tolist()
    if type(bit_count) is not int or bit_count < 34 or len(payload) != (bit_count + 7) // 8:
        raise ValueError("Invalid arithmetic stream length")
    if bit_count % 8 and payload[-1] & ((1 << (8 - bit_count % 8)) - 1):
        raise ValueError("Nonzero arithmetic byte padding")
    bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8), bitorder="big")[
        :bit_count
    ].tobytes()
    if any(bits[-32:]):
        raise ValueError("Invalid arithmetic guard bits")
    table = table.tolist()
    code = int.from_bytes(payload[:4], "big")
    low, high, pos = 0, MASK, 32
    output = np.empty(len(context_list), dtype=np.int32)
    for index, context in enumerate(context_list):
        if not low <= code <= high:
            raise ValueError("Invalid arithmetic state")
        cdf = table[context]
        span = high - low + 1
        value = ((code - low + 1) * TOTAL - 1) // span
        symbol = bisect_right(cdf, value) - 1
        output[index] = symbol
        high = low + span * cdf[symbol + 1] // TOTAL - 1
        low += span * cdf[symbol] // TOTAL
        while True:
            if high < HALF:
                offset = 0
            elif low >= HALF:
                offset = HALF
            elif low >= QUARTER and high < THREE_QUARTERS:
                offset = QUARTER
            else:
                break
            if pos >= bit_count:
                raise ValueError("Truncated arithmetic stream")
            low = (low - offset) << 1
            high = ((high - offset) << 1) | 1
            code = ((code - offset) << 1) | bits[pos]
            pos += 1
    return output
