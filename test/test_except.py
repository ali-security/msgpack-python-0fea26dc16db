#!/usr/bin/env python

from pytest import raises, mark
from msgpack import packb, unpackb, Unpacker, FormatError, StackError, OutOfData

import datetime
import gc
import sys


class DummyException(Exception):
    pass


def test_raise_on_find_unsupported_value():
    with raises(TypeError):
        packb(datetime.datetime.now())


def test_raise_from_object_hook():
    def hook(obj):
        raise DummyException

    raises(DummyException, unpackb, packb({}), object_hook=hook)
    raises(DummyException, unpackb, packb({"fizz": "buzz"}), object_hook=hook)
    raises(DummyException, unpackb, packb({"fizz": "buzz"}), object_pairs_hook=hook)
    raises(DummyException, unpackb, packb({"fizz": {"buzz": "spam"}}), object_hook=hook)
    raises(
        DummyException,
        unpackb,
        packb({"fizz": {"buzz": "spam"}}),
        object_pairs_hook=hook,
    )

    up = Unpacker(object_hook=hook)

    def up_unpack(x):
        up.feed(x)
        return up.unpack()

    raises(DummyException, up_unpack, packb({}))
    raises(DummyException, up_unpack, packb({"fizz": "buzz"}))
    raises(DummyException, up_unpack, packb({"fizz": "buzz"}))
    raises(DummyException, up_unpack, packb({"fizz": {"buzz": "spam"}}))
    raises(
        DummyException,
        up_unpack,
        packb({"fizz": {"buzz": "spam"}}),
    )


def test_invalidvalue():
    incomplete = b"\xd9\x97#DL_"  # raw8 - length=0x97
    with raises(ValueError):
        unpackb(incomplete)

    with raises(OutOfData):
        unpacker = Unpacker()
        unpacker.feed(incomplete)
        unpacker.unpack()

    with raises(FormatError):
        unpackb(b"\xc1")  # (undefined tag)

    with raises(FormatError):
        unpackb(b"\x91\xc1")  # fixarray(len=1) [ (undefined tag) ]

    with raises(StackError):
        unpackb(b"\x91" * 3000)  # nested fixarray(len=1)


def test_strict_map_key():
    valid = {"unicode": 1, b"bytes": 2}
    packed = packb(valid, use_bin_type=True)
    assert valid == unpackb(packed, raw=False, strict_map_key=True)

    invalid = {42: 1}
    packed = packb(invalid, use_bin_type=True)
    with raises(ValueError):
        unpackb(packed, raw=False, strict_map_key=True)


def test_unpacker_should_not_crash_after_exception():
    up = Unpacker()  # default: strict_map_key=True
    up.feed(b"\x83\x73\xc4\x00")  # fixmap(3): int key (rejected) + empty bin8
    try:
        up.unpack()  # ValueError: int is not allowed for map key ...
    except Exception:
        pass
    up.skip()  # SIGSEGV (resumes from a corrupt parser context)


@mark.skipif(
    "not hasattr(sys, 'getrefcount') == True",
    reason="sys.getrefcount() is needed to pass this test",
)
def test_unpacker_reuse_after_object_hook_error_keeps_refcounts():
    maps = []

    def hook(obj):
        maps.append(obj)
        raise DummyException

    up = Unpacker(object_hook=hook)
    up.feed(packb([{b"key": b"value"}]))
    try:
        up.unpack()  # object_hook fails after the key was stored in the map
    except DummyException:
        pass
    gc.collect()
    key, value = list(maps[0].items())[0]
    # The failed unpack must not release the key the map already owns.
    assert sys.getrefcount(key) == sys.getrefcount(value)
    refcnt = sys.getrefcount(key)

    # Reusing the unpacker must not resume with the consumed map key.
    up.feed(b"\x00" * 8)
    for _ in range(8):
        try:
            up.unpack()
        except Exception:
            pass
    gc.collect()
    assert sys.getrefcount(key) == refcnt


@mark.skipif(
    "not hasattr(sys, 'getrefcount') == True",
    reason="sys.getrefcount() is needed to pass this test",
)
def test_unpacker_skip_error_keeps_refcounts():
    up = Unpacker()
    up.feed(packb([[1, 2]]))
    outer = up.unpack()
    inner = outer[0]
    refcnt = sys.getrefcount(inner)

    # skip() fails inside a nested array; cleaning up after the error must not
    # release objects left over from the previous unpack().
    up.feed(b"\x91\x91\xc1")  # fixarray(1) [ fixarray(1) [ (undefined tag) ] ]
    with raises(FormatError):
        up.skip()
    gc.collect()
    assert sys.getrefcount(inner) == refcnt
    assert outer == [[1, 2]]
