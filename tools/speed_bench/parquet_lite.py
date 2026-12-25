"""A small reader for the Parquet files of SPEED-Bench, with the standard library only.

It reads what `datasets` writes for a table of strings, booleans, numbers and lists of them: one or more
row groups, data pages of version 1 and 2, PLAIN and dictionary encodings, levels in the RLE/bit-packed
hybrid, and the codecs UNCOMPRESSED, SNAPPY and GZIP (ZSTD where Python has `compression.zstd`).
Columns nested deeper than one list, and every other encoding or codec, raise `Unsupported`: the caller
can then fall back to pyarrow.

    rows = parquet_lite.read_rows("test-00000-of-00001.parquet")     # a list of dicts, one per row

Format: https://parquet.apache.org/docs/file-format/ and parquet.thrift.
"""
import struct
import zlib

MAGIC = b"PAR1"


class ParquetError(ValueError):
    """The file is not a Parquet file this reader can make sense of."""


class Unsupported(ParquetError):
    """A valid file that uses something this reader leaves out."""


# ---- Thrift, compact protocol: structs come back as {field id: value}, whatever their type.

_STOP, _TRUE, _FALSE, _BYTE, _I16, _I32, _I64, _DOUBLE, _BINARY, _LIST, _SET, _MAP, _STRUCT = range(13)


class _Thrift:
    def __init__(self, buf, pos=0):
        self.buf, self.pos = buf, pos

    def byte(self):
        if self.pos >= len(self.buf):
            raise ParquetError("the metadata end in the middle of a value")
        b = self.buf[self.pos]
        self.pos += 1
        return b

    def varint(self):
        out = shift = 0
        while True:
            b = self.byte()
            out |= (b & 0x7F) << shift
            if not b & 0x80:
                return out
            shift += 7
            if shift > 70:
                raise ParquetError("a number of the metadata has no end")

    def zigzag(self):
        n = self.varint()
        return (n >> 1) ^ -(n & 1)

    def binary(self):
        n = self.varint()
        if self.pos + n > len(self.buf):
            raise ParquetError("a string of the metadata is longer than the metadata")
        out = self.buf[self.pos:self.pos + n]
        self.pos += n
        return bytes(out)

    def value(self, kind):
        if kind == _TRUE:
            return True
        if kind == _FALSE:
            return False
        if kind == _BYTE:
            b = self.byte()
            return b - 256 if b > 127 else b
        if kind in (_I16, _I32, _I64):
            return self.zigzag()
        if kind == _DOUBLE:
            self.pos += 8
            return struct.unpack_from("<d", self.buf, self.pos - 8)[0]
        if kind == _BINARY:
            return self.binary()
        if kind in (_LIST, _SET):
            head = self.byte()
            n, elem = head >> 4, head & 0x0F
            if n == 15:
                n = self.varint()
            if n > len(self.buf) - self.pos:
                raise ParquetError("a list of the metadata is longer than the metadata")
            # In a list a boolean is a byte of its own.
            return [self.byte() == _TRUE if elem in (_TRUE, _FALSE) else self.value(elem) for _ in range(n)]
        if kind == _MAP:
            n = self.varint()
            if n == 0:
                return {}
            if n > len(self.buf) - self.pos:
                raise ParquetError("a map of the metadata is longer than the metadata")
            kinds = self.byte()
            return {self.value(kinds >> 4): self.value(kinds & 0x0F) for _ in range(n)}
        if kind == _STRUCT:
            return self.struct()
        raise ParquetError(f"the metadata hold a value of the unknown kind {kind}")

    def struct(self):
        out, field = {}, 0
        while True:
            head = self.byte()
            if head == _STOP:
                return out
            delta, kind = head >> 4, head & 0x0F
            field = field + delta if delta else self.zigzag()
            out[field] = self.value(kind)


# ---- Codecs.


def snappy_decompress(data):
    """Raw Snappy (no framing), as Parquet stores it."""
    data = bytes(data)
    n = shift = pos = 0
    while True:
        if pos >= len(data):
            raise ParquetError("a Snappy block without its length")
        b = data[pos]
        pos += 1
        n |= (b & 0x7F) << shift
        if not b & 0x80:
            break
        shift += 7
    out = bytearray()
    end = len(data)
    while pos < end:
        tag = data[pos]
        pos += 1
        kind = tag & 3
        if kind == 0:
            size = tag >> 2
            if size >= 60:
                extra = size - 59
                size = int.from_bytes(data[pos:pos + extra], "little")
                pos += extra
            size += 1
            if pos + size > end:
                raise ParquetError("a Snappy literal runs past the end of its block")
            out += data[pos:pos + size]
            pos += size
            continue
        if pos + (1 << (kind - 1)) > end:
            raise ParquetError("a Snappy copy offset runs past the end of its block")
        if kind == 1:
            size = ((tag >> 2) & 7) + 4
            offset = ((tag >> 5) << 8) | data[pos]
            pos += 1
        elif kind == 2:
            size = (tag >> 2) + 1
            offset = int.from_bytes(data[pos:pos + 2], "little")
            pos += 2
        else:
            size = (tag >> 2) + 1
            offset = int.from_bytes(data[pos:pos + 4], "little")
            pos += 4
        start = len(out) - offset
        if offset == 0 or start < 0:
            raise ParquetError("a Snappy copy from before the start of its block")
        if len(out) + size > n:
            raise ParquetError(f"a Snappy block of more than the {n} bytes that it says it has")
        if offset >= size:
            out += out[start:start + size]
        else:
            # The copy overlaps what it writes: the last `offset` bytes, again and again.
            chunk = bytes(out[start:])
            out += (chunk * (size // offset + 1))[:size]
    if len(out) != n:
        raise ParquetError(f"a Snappy block of {len(out)} bytes that says it has {n}")
    return bytes(out)


def _decompress(codec, data, size):
    decoded = _decode(codec, data)
    if len(decoded) != size:
        raise ParquetError(f"a decoded page of {len(decoded)} bytes where {size} were expected")
    return decoded


def _decode(codec, data):
    if codec == 0:
        return bytes(data)
    if codec == 1:
        return snappy_decompress(data)
    if codec == 2:
        return zlib.decompress(bytes(data), 31)
    if codec == 6:
        try:
            from compression import zstd  # Python 3.14
        except ImportError as exc:
            raise Unsupported("the file is compressed with ZSTD, which this Python cannot read") from exc
        return zstd.decompress(bytes(data))
    names = {3: "LZO", 4: "BROTLI", 5: "LZ4", 7: "LZ4_RAW"}
    raise Unsupported(f"the file is compressed with {names.get(codec, f'codec {codec}')}")


# ---- Encodings.


def _hybrid(buf, pos, end, width, count):
    """`count` numbers of `width` bits from the RLE/bit-packed hybrid in buf[pos:end]."""
    if end > len(buf):
        raise ParquetError("a run of levels or dictionary indices extends beyond its page")
    out = []
    if width == 0:
        return [0] * count
    nbytes = (width + 7) // 8
    mask = (1 << width) - 1
    while len(out) < count:
        if pos >= end:
            raise ParquetError("a run of levels or dictionary indices ends too early")
        head = shift = 0
        while True:
            if pos >= end or shift > 63:
                raise ParquetError("a run of levels or dictionary indices ends too early")
            b = buf[pos]
            pos += 1
            head |= (b & 0x7F) << shift
            if not b & 0x80:
                break
            shift += 7
        size = (head >> 1) * width if head & 1 else nbytes
        if size > end - pos or (not head & 1 and head >> 1 > count + 8):
            raise ParquetError("a run of levels or dictionary indices is longer than its page")
        if head & 1:
            groups = head >> 1
            bits = int.from_bytes(buf[pos:pos + size], "little")
            pos += size
            out.extend((bits >> (i * width)) & mask for i in range(groups * 8))
        else:
            value = int.from_bytes(buf[pos:pos + nbytes], "little")
            pos += nbytes
            out.extend([value] * (head >> 1))
    del out[count:]
    return out


_PLAIN_NUMBERS = {1: ("<i", 4), 2: ("<q", 8), 4: ("<f", 4), 5: ("<d", 8)}


def _plain(buf, pos, kind, count, strings):
    """`count` values of the physical type `kind`, and where they end."""
    if kind == 6:
        out = []
        for _ in range(count):
            if pos + 4 > len(buf):
                raise ParquetError("a string length runs past the end of its page")
            n = int.from_bytes(buf[pos:pos + 4], "little")
            pos += 4
            raw = bytes(buf[pos:pos + n])
            if len(raw) != n:
                raise ParquetError("a string runs past the end of its page")
            out.append(raw.decode("utf-8") if strings else raw)
            pos += n
        return out, pos
    if kind == 0:
        size = (count + 7) // 8
        if pos + size > len(buf):
            raise ParquetError("a page of booleans ends too early")
        bits = int.from_bytes(buf[pos:pos + size], "little")
        return [bool((bits >> i) & 1) for i in range(count)], pos + size
    if kind in _PLAIN_NUMBERS:
        fmt, size = _PLAIN_NUMBERS[kind]
        if pos + size * count > len(buf):
            raise ParquetError("a page of numbers ends too early")
        return [v[0] for v in struct.iter_unpack(fmt, bytes(buf[pos:pos + size * count]))], pos + size * count
    raise Unsupported(f"a column of the physical type {kind}")


# ---- The file.

_REQUIRED, _OPTIONAL, _REPEATED = 0, 1, 2
_UTF8 = 0  # ConvertedType


class _Leaf:
    __slots__ = ("path", "kind", "strings", "max_def", "max_rep", "list_def", "top_def")


def _leaves(schema):
    """The columns of the flattened schema tree, each with what its levels mean."""
    leaves, pos = [], 1

    def walk(path, defs, reps, list_def, top_def):
        nonlocal pos
        el = schema[pos]
        pos += 1
        name = el.get(4, b"").decode("utf-8")
        rep = el.get(3, _REQUIRED)
        defs += rep != _REQUIRED
        reps += rep == _REPEATED
        if rep == _REPEATED:
            list_def = defs
        if not path:
            top_def = defs
        path = path + [name]
        children = el.get(5, 0)
        if children:
            for _ in range(children):
                walk(path, defs, reps, list_def, top_def)
            return
        leaf = _Leaf()
        leaf.path, leaf.kind, leaf.max_def, leaf.max_rep, leaf.list_def, leaf.top_def = path, el.get(1), defs, reps, list_def, top_def
        # A string by its converted type, or by its logical type (field 10, STRING is 1).
        leaf.strings = el.get(6) == _UTF8 or 1 in el.get(10, {})
        leaves.append(leaf)

    for _ in range(schema[0].get(5, 0)):
        walk([], 0, 0, 0, 0)
    return leaves


def _sane(n, left):
    if not isinstance(n, int) or not 0 < n <= left:
        raise ParquetError(f"a page of {n!r} values where its column has {left} left")


def _column(buf, meta, leaf):
    """The repetition levels, definition levels and values of one column chunk."""
    codec, total = meta.get(4, 0), meta[5]
    pos = meta[9]
    if not isinstance(total, int) or not 0 <= total <= 8 * len(buf) + 8:
        raise ParquetError(f"a column of {total!r} values in a file of {len(buf)} bytes")
    if meta.get(11):
        pos = min(pos, meta[11])
    width_def, width_rep = leaf.max_def.bit_length(), leaf.max_rep.bit_length()
    reps, defs, values, dictionary, seen = [], [], [], None, 0
    while seen < total:
        reader = _Thrift(buf, pos)
        head = reader.struct()
        body, size = reader.pos, head[3]
        if not isinstance(size, int) or size < 0 or body + size > len(buf):
            raise ParquetError("a page runs past the end of the file")
        pos = body + size
        page = head.get(1)
        if page == 2:
            data = _decompress(codec, buf[body:pos], head[2])
            dictionary, _ = _plain(data, 0, leaf.kind, head[7][1], leaf.strings)
            continue
        if page == 0:
            h = head[5]
            n, encoding = h[1], h[2]
            _sane(n, total - seen)
            data = _decompress(codec, buf[body:pos], head[2])
            at = 0
            page_reps = page_defs = None
            if leaf.max_rep:
                length = int.from_bytes(data[at:at + 4], "little")
                page_reps = _hybrid(data, at + 4, at + 4 + length, width_rep, n)
                at += 4 + length
            if leaf.max_def:
                length = int.from_bytes(data[at:at + 4], "little")
                page_defs = _hybrid(data, at + 4, at + 4 + length, width_def, n)
                at += 4 + length
        elif page == 3:
            h = head[8]
            n, encoding = h[1], h[4]
            _sane(n, total - seen)
            len_def, len_rep = h.get(5, 0), h.get(6, 0)
            if min(len_def, len_rep) < 0 or len_def + len_rep > size:
                raise ParquetError("the levels run past the end of their page")
            page_reps = _hybrid(buf, body, body + len_rep, width_rep, n) if leaf.max_rep else None
            page_defs = _hybrid(buf, body + len_rep, body + len_rep + len_def, width_def, n) if leaf.max_def else None
            rest = buf[body + len_rep + len_def:pos]
            data = _decompress(codec if h.get(7, True) else 0, rest, head[2] - len_rep - len_def)
            at = 0
        else:
            continue  # an index page
        present = n if page_defs is None else sum(1 for d in page_defs if d == leaf.max_def)
        if encoding in (2, 8):
            if dictionary is None:
                raise ParquetError("a page of dictionary indices without a dictionary")
            width = data[at] if present else 0
            try:
                values.extend(dictionary[i] for i in _hybrid(data, at + 1, len(data), width, present))
            except IndexError as exc:
                raise ParquetError("a dictionary index beyond its dictionary") from exc
        elif encoding == 0:
            values.extend(_plain(data, at, leaf.kind, present, leaf.strings)[0])
        elif encoding == 3 and leaf.kind == 0:
            length = int.from_bytes(data[at:at + 4], "little")
            values.extend(bool(v) for v in _hybrid(data, at + 4, at + 4 + length, 1, present))
        else:
            raise Unsupported(f"column {'.'.join(leaf.path)} uses encoding {encoding}")
        reps.extend(page_reps if page_reps is not None else ())
        defs.extend(page_defs if page_defs is not None else ())
        seen += n
    return reps, defs, values


def _assemble(leaf, reps, defs, values, rows):
    """One Python value per row from the levels of a column: a scalar, or a list for a repeated field."""
    out, it = [], iter(values)
    if leaf.max_rep == 0:
        if not leaf.max_def:
            out = list(values)
        else:
            out = [next(it) if d == leaf.max_def else None for d in defs]
    else:
        for r, d in zip(reps, defs):
            if r == 0:
                if d < leaf.list_def:
                    # No element: the field is null, or its list is empty.
                    out.append(None if d < leaf.top_def or d < leaf.list_def - 1 else [])
                    continue
                out.append([])
            elif not out or out[-1] is None:
                raise ParquetError(f"column {'.'.join(leaf.path)}: an element without its row")
            out[-1].append(next(it) if d == leaf.max_def else None)
    if len(out) != rows:
        raise ParquetError(f"column {'.'.join(leaf.path)} has {len(out)} rows where its row group has {rows}")
    return out


def read_rows(path):
    """Every row of the file at `path` as a dict from the name of a top-level field to its value."""
    with open(path, "rb") as f:
        buf = memoryview(f.read())
    if len(buf) < 12 or buf[:4] != MAGIC or buf[-4:] != MAGIC:
        raise ParquetError(f"{path}: not a Parquet file")
    size = int.from_bytes(buf[-8:-4], "little")
    if size + 12 > len(buf):
        raise ParquetError(f"{path}: the metadata are longer than the file")
    try:
        footer = _Thrift(buf[len(buf) - 8 - size:len(buf) - 8])
        meta = footer.struct()
        if footer.pos != size:
            raise ParquetError(f"{path}: the metadata end {size - footer.pos} bytes before their length says")
        leaves = _leaves(meta[2])
        for leaf in leaves:
            if leaf.max_rep > 1:
                raise Unsupported(f"{path}: column {'.'.join(leaf.path)} is a list of lists")
        rows = []
        for group in meta.get(4, []):
            n = group[3]
            columns = {}
            for chunk, leaf in zip(group[1], leaves):
                if chunk.get(1):
                    raise Unsupported(f"{path}: a column in another file")
                reps, defs, values = _column(buf, chunk[3], leaf)
                columns[leaf.path[0]] = _assemble(leaf, reps, defs, values, n)
            names = list(columns)
            rows.extend(dict(zip(names, row)) for row in zip(*(columns[name] for name in names)))
        if len(rows) != meta[3]:
            raise ParquetError(f"{path}: {len(rows)} rows where the metadata say {meta[3]}")
        return rows
    except ParquetError:
        raise
    except (KeyError, IndexError, TypeError, AttributeError, ValueError, OverflowError, MemoryError, struct.error, zlib.error) as exc:
        raise ParquetError(f"{path}: damaged or unusual Parquet metadata or pages ({type(exc).__name__}: {exc})") from exc
