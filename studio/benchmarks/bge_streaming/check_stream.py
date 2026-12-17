import threading
import unittest

from stream import Stopped, process


class Tests(unittest.TestCase):
    def simulate(self, sizes, pack=False, cancel=False, switch=False, mutate=False):
        owner = threading.get_ident()
        self.saved = []
        self.calls = []
        self.produced = 0
        self.ok = True

        def rows():
            for doc, n in enumerate(sizes):
                for i in range(n):
                    self.produced += 1
                    yield doc, i, "x", i + 1 == n

        def encode(xs):
            self.assertEqual(owner, threading.get_ident())
            if sizes[0] == 1000 and not self.calls:
                self.assertLessEqual(self.produced, 193)
            self.calls.append(len(xs))
            if cancel:
                self.ok = False
            return xs, "wrong" if switch and len(self.calls) == 2 else "same"

        def save(item):
            if mutate:
                raise Stopped
            self.saved.append((item[0], len(item[1]), item[4]))

        process(
            rows,
            lambda ts: [(x, True) for x in ts],
            encode,
            save,
            lambda: self.ok,
            "same",
            pack,
            {},
        )

    def test_large(self):
        self.simulate([1000])
        self.assertEqual(self.calls, [64] * 15 + [40])
        self.assertEqual(self.saved, [(0, 1000, 1000)])

    def test_pack(self):
        self.simulate([3, 64, 61], True)
        self.assertEqual(self.calls, [64, 64])
        self.assertEqual(self.saved, [(0, 3, 3), (1, 64, 64), (2, 61, 61)])

    def test_abort(self):
        for key in ("cancel", "switch", "mutate"):
            with self.assertRaises(Stopped):
                self.simulate([1000], **{key: True})
            self.assertEqual(self.saved, [])

    def test_bytes(self):
        def rows():
            for i in range(10):
                yield 0, i, "x" * 200000, i == 9

        sizes = []

        def enc(xs):
            sizes.append(len(xs))
            return xs, 1

        process(
            rows,
            lambda ts: [(x, False) for x in ts],
            enc,
            lambda x: None,
            lambda: True,
            1,
            True,
            {},
        )
        self.assertEqual(sizes, [5, 5])
