import unittest
from web import states, update_presence


class SlowFrames(unittest.TestCase):
    def setUp(self):
        states.clear()

    def test_normal_slow_frames_confirm_owner(self):
        self.assertIsNone(update_presence('a', True, 0)[1])
        state, event, reset = update_presence('a', True, 3)
        self.assertEqual(event, 'present')
        self.assertFalse(reset)
        self.assertTrue(state.state)

    def test_stale_feed_resets(self):
        update_presence('a', True, 0)
        update_presence('a', True, 3)
        state, event, reset = update_presence('a', True, 14)
        self.assertTrue(reset)
        self.assertIsNone(event)
        self.assertIsNone(state.state)

    def test_unknown_face_confirms_absence(self):
        update_presence('a', False, 0)
        self.assertIsNone(update_presence('a', False, 3)[1])
        self.assertEqual(update_presence('a', False, 6)[1], 'absent')
