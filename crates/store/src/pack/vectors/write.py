"""Writes the pack vectors beside this file: `python3 -I write.py` (3.14 or later).

This is a second writer of the pack format, made from docs/archive.md alone.
It shares no code with the Rust reader and writer, and has its own BLAKE3, so
a mistake in one is not repeated in the other. cases.json says what a reader
must make of each file; it is written by hand below, next to each case.
"""
import base64, copy, json, pathlib, struct
from compression import zstd

HERE = pathlib.Path(__file__).parent

# BLAKE3, from the specification.
IV = (0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19)
ORDER = (2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8)
M = 0xFFFFFFFF


def compress(cv, words, counter, length, flags):
    s = [*cv, *IV[:4], counter & M, counter >> 32, length, flags]

    def mix(a, b, c, d, x, y):
        for (value, r1, r2) in ((x, 16, 12), (y, 8, 7)):
            s[a] = (s[a] + s[b] + value) & M
            s[d] = ((s[d] ^ s[a]) >> r1 | (s[d] ^ s[a]) << (32 - r1)) & M
            s[c] = (s[c] + s[d]) & M
            s[b] = ((s[b] ^ s[c]) >> r2 | (s[b] ^ s[c]) << (32 - r2)) & M

    for turn in range(7):
        for i in range(4):
            mix(i, i + 4, i + 8, i + 12, words[2 * i], words[2 * i + 1])
        for i in range(4):
            mix(i, (i + 1) % 4 + 4, (i + 2) % 4 + 8, (i + 3) % 4 + 12, words[8 + 2 * i], words[9 + 2 * i])
        words = [words[i] for i in ORDER]
    return [s[i] ^ s[i + 8] for i in range(8)]


def words(block):
    return list(struct.unpack("<16I", block.ljust(64, b"\0")))


def blake3(data):
    def node(start, end):
        """The inputs of this subtree's last compression, without the root flag."""
        if end - start <= 1024:
            chunk, cv = data[start:end], list(IV)
            blocks = [chunk[i:i + 64] for i in range(0, len(chunk), 64)] or [b""]
            for i, block in enumerate(blocks[:-1]):
                cv = compress(cv, words(block), start // 1024, 64, 1 if i == 0 else 0)
            flags = 2 | (1 if len(blocks) == 1 else 0)
            return cv, words(blocks[-1]), start // 1024, len(blocks[-1]), flags
        chunks = (end - start + 1023) // 1024
        left = 1 << ((chunks - 1).bit_length() - 1)
        middle = start + left * 1024
        return list(IV), compress(*node(start, middle)) + compress(*node(middle, end)), 0, 64, 4

    cv, block, counter, length, flags = node(0, len(data))
    return struct.pack("<8I", *compress(cv, block, counter, length, flags | 8))


assert blake3(b"").hex() == "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
assert blake3(b"abc").hex() == "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85"
# The published vector of 1025 bytes, which spans two chunks.
assert blake3(bytes(i % 251 for i in range(1025))).hex() == "d00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444"


def hash_of(data):
    return blake3(data).hex()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode()


def encoding(data, says=None):
    """One blob: a zstd frame with its checksum, the frame index, the seek table."""
    frame = zstd.compress(data, options={
        zstd.CompressionParameter.compression_level: 3,
        zstd.CompressionParameter.checksum_flag: 1,
    })
    decoded = len(data) if says is None else says
    index = b"HBINDEX3" + blake3(data) + b"\0" + bytes(32) + struct.pack("<QQQ", 1, len(frame), decoded) + blake3(frame)
    skipped = struct.pack("<II", 0x184D2A51, len(index) + 16) + index + struct.pack("<Q", len(index)) + b"HBFRAME3"
    seek = struct.pack("<IIIIIIIBI", 0x184D2A5E, 2 * 8 + 9, len(frame), decoded, len(skipped), 0, 2, 0, 0x8F92EAB1)
    stored = frame + skipped + seek
    place = {"stored": len(stored), "length": decoded, "index": hash_of(index), "encoded": hash_of(stored)}
    return stored, place


HEAD = struct.pack("<II", 0x184D2A50, 8) + b"PLPACK\0\x01"


class Pack:
    def __init__(self, archive, cut, requires=(), at=1_000_000):
        self.file = bytearray(HEAD)
        self.catalog = []
        self.groups = []
        self.manifest = {
            "format": "polylogue-pack", "version": 1, "features": [],
            "exporter": {"archive": archive, "build": "vector", "at": at},
            "cut": cut, "requires": list(requires), "groups": self.groups, "counts": {}, "omissions": [],
        }

    def put(self, data, says=None):
        stored, place = encoding(data, says)
        place = {"offset": len(self.file), **place}
        self.file += stored
        return place

    def blob(self, data, says=None):
        self.catalog.append({"kind": "blob", "blob": hash_of(data), **self.put(data, says)})
        return hash_of(data)

    def group(self, kind, records):
        data = b"".join(canonical(record) + b"\n" for record in records)
        self.groups.append({"kind": kind, "records": len(records), "hash": hash_of(data), **self.put(data)})
        for record in records:
            counts = self.manifest["counts"]
            counts[record["kind"]] = counts.get(record["kind"], 0) + 1

    def seal(self):
        if self.catalog:
            self.group("catalog", self.catalog)
        data = canonical(self.manifest)
        place = self.put(data)
        self.id = hash_of(data)
        self.file += struct.pack("<II", 0x184D2A50, 128) + b"PLPACKFT"
        self.file += struct.pack("<QQQ", place["offset"], place["stored"], place["length"])
        self.file += blake3(data) + bytes.fromhex(place["index"]) + bytes.fromhex(place["encoded"])
        return bytes(self.file)


# The world of the vectors. Archive A recorded a hook stream; B continued it.
A, B = "a" * 32, "b" * 32
HOOKS = {"id": "0123456789abcdef0123456789abcdef", "origin": "hook-spool"}
PLACE = {
    "machine": "machine-one", "host": "morrow", "path_b64": base64.b64encode(b"/spool/hooks/7-41-9.ndjson").decode(),
    "device": 1, "inode": 41, "length": None, "mtime_ns": 5_000, "ctime_ns": 5_000, "seen_at": 6,
    "reading": None, "import": None,
}
# Two hooks with equal bytes and no event ID: two occurrences, one blob.
SAME = b'{"at_ns":"7000","event":"Stop","provider":"claude-code","session_id":"one","payload":{}}\n'
OTHER = b'{"at_ns":"9000","event":"Stop","provider":"claude-code","session_id":"one","payload":{"n":2}}\n'
TAIL = b'{"at_ns":"9900","event":"SessionEnd","provider":"claude-code","session_id":"one","payload":{}}\n'


def entry(sequence, step, recorder=A, stamp=None, **place):
    return {
        "kind": "entry", "recorder": recorder, "sequence": sequence, "stamp": stamp or sequence * 1000,
        "input": HOOKS, "step": step, "place": {**PLACE, **place}, "order": "recorded", "made": None, "sources": None,
    }


def step(kind, offset, *blobs, chain=(A, 1), compared=None):
    """Bytes added at `offset`, each given as (data, start, length)."""
    extents = [[hash_of(data), start, length] for data, start, length in blobs]
    return {
        "kind": kind, "chain": list(chain), "offset": offset,
        "length": offset + sum(length for _, _, length in blobs), "extents": extents, "compared": compared,
    }


N = len(SAME)
FIRST = entry(1, step("first", 0, (SAME, 0, N)), length=N)
AGAIN = entry(2, step("appended", N, (SAME, 0, N)), length=2 * N)
THIRD = entry(3, step("appended", 2 * N, (OTHER, 0, len(OTHER))), length=2 * N + len(OTHER))
GONE = entry(4, {"kind": "gone", "revision": [A, 3]})
MORE = entry(1, step("appended", 2 * N + len(OTHER), (TAIL, 0, len(TAIL))), recorder=B, stamp=9_000)
CASES = {}


def case(name, data, outcome, says, after=(), **counts):
    """`after`: the vectors imported before it. `counts`: outcomes by name."""
    (HERE / f"{name}.pack").write_bytes(data)
    CASES[name] = {"after": list(after), "outcome": outcome, "says": says, "counts": counts}


def start(entries=(FIRST, AGAIN, THIRD), cut=None, requires=(), blobs=(SAME, OTHER)):
    pack = Pack(A, cut or {"inputs": {A: [1, len(entries)]}}, requires)
    for data in blobs:
        pack.blob(data)
    if entries:
        pack.group("inputs", list(entries))
    return pack


stream = start()
STREAM = stream.seal()
case("stream", STREAM, "accepted", "three hooks, the first two equal byte for byte: three occurrences, two blobs", accepted=3)

case("stream-again", STREAM, "repeated", "the same file twice", after=["stream"], repeated=3)

pack = Pack(A, {"inputs": {A: [1, 4]}})
pack.blob(SAME + OTHER)
whole = hash_of(SAME + OTHER)
parts = [copy.deepcopy(item) for item in (THIRD, GONE, FIRST, AGAIN)]
pack.group("inputs", parts[:1])
pack.group("inputs", parts[1:])
pack.blob(SAME)
pack.blob(OTHER)
case("repartitioned", pack.seal(), "accepted",
     "the same entries in another order and grouping, one more entry, and a blob nothing names",
     after=["stream"], accepted=1, repeated=3)

# Whole original files laid end to end, their own order lost: two hooks in one
# second without IDs, a record cut off before its newline with a complete one
# after it on the same line, and a time that goes backwards.
FILES = [
    b'{"event":"Stop","session_id":"one","timestamp":"2026-08-29T10:00:01Z"}\n',
    b'{"event":"Stop","session_id":"one","timestamp":"2026-08-29T10:00:01Z"}\n',
    b'{"event":"PreToolUse","session_id":"one","timest{"event":"Stop","session_id":"two","timestamp":"2026-08-29T09:59:58Z"}\n',
]
found, at = [], 0
for number, data in enumerate(FILES):
    found.append({"start": at, "length": len(data), "input": f"{number:032x}", "seen_at": 7 + number,
                  "path_b64": base64.b64encode(b"/hooks/%d.json" % number).decode()})
    at += len(data)
SOURCES = b"".join(canonical(line) + b"\n" for line in found)
pack = Pack(A, {"inputs": {A: [1, 1]}})
for data in dict.fromkeys(FILES):
    pack.blob(data)
pack.blob(SOURCES)
pack.group("inputs", [{**entry(1, step("imported", 0, *((data, 0, len(data)) for data in FILES))),
                       "place": None, "order": "assigned", "sources": hash_of(SOURCES)}])
case("assembled", pack.seal(), "accepted",
     "three original files as one stream: every byte kept, and where each range was found", accepted=1)

pack = Pack(B, {"inputs": {B: [1, 1]}}, [stream.id])
pack.blob(TAIL)
pack.group("inputs", [MORE])
CONTINUED = pack.seal()
case("continued", CONTINUED, "accepted", "archive B appends to the chain archive A started", after=["stream"], accepted=1)
case("continued-alone", CONTINUED, "missing", "the pack it requires was never imported", missing=1)

pack = start([FIRST, entry(2, step("appended", N, (OTHER, 0, len(OTHER))), length=N + len(OTHER))])
case("conflicting", pack.seal(), "conflicting", "entry 2 of archive A with other bytes: both are kept",
     after=["stream"], repeated=1, conflicting=1)


# Same two sequence numbers in copies that went on writing independently.
# Equality of the first acquisition does not depend on its commit identity.
def witnessed(first, second, data):
    pack = start([{**FIRST, "commit": first * 32},
                  {**entry(2, step("appended", N, (data, 0, len(data))), length=N + len(data)),
                   "commit": second * 32, "basis": [[A, 1], first * 32, hash_of(canonical(FIRST))]}])
    pack.manifest["features"] = ["entry-commit"]
    return pack.seal()


case("witnessed", witnessed("0", "1", SAME), "accepted", "a witnessed chain", accepted=2)
case("converted", witnessed("2", "3", SAME), "repeated", "same acquisitions, new commit identities",
     after=["witnessed"], repeated=2)
case("fork", witnessed("2", "3", OTHER), "accepted", "a second continuation of the shared prefix",
     after=["witnessed"], repeated=1, accepted=1)
case("contradiction", witnessed("0", "1", OTHER), "conflicting", "one commit and sequence cannot state two things",
     after=["witnessed"], repeated=1, conflicting=1)


# One defect each, and otherwise whole: every hash that can still agree does.
def broken(name, outcome, says, pack):
    case(name, pack.seal() if isinstance(pack, Pack) else pack, outcome, says)


def flipped(at):
    data = bytearray(STREAM)
    data[at] ^= 1
    return bytes(data)


broken("flipped-blob", "corrupt", "one bit of the first blob's frame", flipped(16 + 20))
broken("flipped-manifest", "corrupt", "one bit of the manifest's frame", flipped(len(STREAM) - 136 - 400))
broken("flipped-foot", "corrupt", "one bit of the manifest hash in the foot", flipped(len(STREAM) - 80))
broken("cut-short", "malformed", "the last byte is missing, so there is no foot", STREAM[:-1])
broken("head-only", "malformed", "a head and nothing else", HEAD)
broken("other-version", "malformed", "version 2 in the head", HEAD[:-1] + b"\x02" + STREAM[16:])

pack = start(); pack.manifest["features"] = ["sealed"]
broken("unknown-feature", "malformed", "it needs a feature no reader of version 1 knows", pack)
pack = start(); pack.manifest["comment"] = "hello"
broken("unknown-field", "malformed", "a manifest field this version does not define", pack)
pack = start(); pack.file += struct.pack("<II", 0x184D2A50, 4) + b"note"
broken("uncovered-bytes", "malformed", "bytes no part of the manifest covers", pack)
pack = start(); pack.catalog.append(dict(pack.catalog[0]))
broken("blob-twice", "malformed", "one blob in the catalog twice", pack)
pack = start([FIRST, AGAIN, THIRD, AGAIN], {"inputs": {A: [1, 3]}})
broken("entry-twice", "malformed", "one entry in the pack twice", pack)
pack = start([FIRST, THIRD], {"inputs": {A: [1, 3]}})
broken("entry-left-out", "malformed", "the cut covers entry 2, which is not there", pack)
pack = start(); pack.manifest["counts"]["entry"] = 2
broken("wrong-count", "malformed", "three entries counted as two", pack)
pack = start([entry(1, step("first", 0, (SAME, 0, N + 1)), length=N + 1)])
broken("extent-past-blob", "malformed", "an extent one byte longer than its blob", pack)
short = step("first", 0, (SAME, 0, N)); short["length"] = N + 5
pack = start([entry(1, short, length=N + 5)])
broken("extents-do-not-tile", "malformed", "a step five bytes longer than its extents", pack)
pack = start([FIRST, entry(2, step("appended", N + 1, (SAME, 0, N)), length=2 * N + 1), THIRD])
broken("gap-in-chain", "malformed", "a step that starts one byte after its chain's end", pack)
pack = start([FIRST, entry(2, step("appended", N, (SAME, 0, N)), stamp=1000), THIRD])
broken("stamp-does-not-rise", "malformed", "two entries of one input with one stamp", pack)
pack = start(blobs=(SAME,))
broken("blob-left-out", "missing", "an entry names a blob that no pack holds", pack)
pack = Pack(A, {"inputs": {A: [1, 3]}}); pack.blob(SAME, says=1 << 31); pack.blob(OTHER); pack.group("inputs", [FIRST, AGAIN, THIRD])
broken("false-length", "malformed", "a blob that says it decodes to 2 GiB", pack)
two = SAME.replace(b'"one"', b'"two"')  # as long as SAME
pack = start([entry(1, step("first", 0, (two, 0, N)), length=N)], blobs=(SAME,)); pack.catalog[0]["blob"] = hash_of(two)
broken("wrong-name", "corrupt", "a whole blob under the name of the one an entry names", pack)

(HERE / "cases.json").write_text(json.dumps(CASES, indent=1, ensure_ascii=False) + "\n")
print(len(CASES), "cases,", sum(p.stat().st_size for p in HERE.glob("*.pack")), "bytes")
