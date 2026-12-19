import unittest

from pinned import matches


class TestPin(unittest.TestCase):
    def test_prep_does_not_wait_for_snapshot(self):
        def snapshot():
            self.fail()

        self.assertTrue(matches(False, True, snapshot))

    def test_restart_or_swap(self):
        self.assertFalse(matches(False, False, lambda: True))
        self.assertFalse(matches(True, False, lambda: True))
        self.assertFalse(matches(True, True, lambda: False))
        self.assertTrue(matches(True, True, lambda: True))
