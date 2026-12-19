import threading
import unittest

from ahead import Stopped, fits, run


class Tests(unittest.TestCase):
    def test_limits(self):
        self.assertTrue(fits(256, 1048576))
        self.assertFalse(fits(257, 1))
        self.assertFalse(fits(1, 1048577))

    def test_bound(self):
        owner = threading.get_ident()
        prepared = []
        wrote = []
        ready = threading.Event()
        writing = threading.Event()
        release = threading.Event()

        def prep(i):
            prepared.append(i)
            if i == 1:
                ready.set()
            return i

        def encode(i):
            self.assertEqual(threading.get_ident(), owner)
            if i == 0:
                self.assertTrue(ready.wait(2))
                self.assertEqual(prepared, [0, 1])
            if i == 1:
                self.assertTrue(writing.wait(2))
                release.set()
            return i

        def write(i):
            if i == 0:
                writing.set()
                self.assertTrue(release.wait(2))
            wrote.append(i)

        run(range(6), prep, encode, write, lambda: True)
        self.assertEqual(wrote, list(range(6)))

    def test_cancel_identity(self):
        for cause in ("cancel", "changed"):
            valid = [True]
            saved = []

            def encode(i):
                valid[0] = False
                return i

            with self.assertRaises(Stopped):
                run(range(4), int, encode, saved.append, lambda: valid[0])
            self.assertFalse(saved)

    def test_refused_write(self):
        called = []

        def write(i):
            called.append(i)
            raise ValueError

        with self.assertRaises(ValueError):
            run(range(5), int, int, write, lambda: True)
        self.assertEqual(called, [0])

    def test_oversize(self):
        owner = threading.get_ident()
        out = []

        def prep(i):
            if i == 1 and threading.get_ident() != owner:
                return None
            return i

        run(range(3), prep, int, out.append, lambda: True)
        self.assertEqual(out, [0, 1, 2])

    def test_oversized_write_drains(self):
        owner = threading.get_ident()
        saved = []

        def save(i):
            if i == 1:
                self.assertEqual(owner, threading.get_ident())
            saved.append(i)

        run(range(3), int, int, save, lambda: True, async_ok=lambda i: i != 1)
        self.assertEqual(saved, [0, 1, 2])
