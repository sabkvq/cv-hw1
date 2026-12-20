import unittest
from presence import Presence


class Transitions(unittest.TestCase):
    def test_debounce_and_once(self):
        p = Presence(2, 5)
        self.assertIsNone(p.update(True, 0))
        self.assertIsNone(p.update(True, 1))
        self.assertEqual(p.update(True, 2), 'present')
        self.assertIsNone(p.update(True, 3))
        self.assertIsNone(p.update(False, 4))
        self.assertIsNone(p.update(True, 7))
        self.assertIsNone(p.update(False, 8))
        self.assertEqual(p.update(False, 13), 'absent')
        self.assertIsNone(p.update(False, 20))

    def test_startup_absent(self):
        p = Presence()
        self.assertIsNone(p.update(False, 0))
        self.assertEqual(p.update(False, 5), 'absent')

    def test_flicker_does_not_enter(self):
        p = Presence()
        for now in range(10):
            self.assertIsNone(p.update(now % 2 == 0, now))
