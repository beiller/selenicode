import os
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import conversation


class TestArchiveConversation(unittest.TestCase):
    def test_list_content_does_not_crash_and_shows_image_note(self):
        with tempfile.TemporaryDirectory() as d:
            old = conversation.CONVERSATION_DIR
            conversation.CONVERSATION_DIR = pathlib.Path(d)
            try:
                messages = [
                    {"role": "user", "content": "look at this"},
                    {
                        "role": "tool",
                        "tool_call_id": "call_1",
                        "content": [
                            {"type": "text", "text": "Image loaded from /x.png (image/png)"},
                            {"type": "image_ref", "path": "/x.png", "mime": "image/png"},
                        ],
                    },
                ]
                path = conversation.archive_conversation("sess1", messages)
                with open(path) as f:
                    text = f.read()
            finally:
                conversation.CONVERSATION_DIR = old
        self.assertIn("[image: /x.png]", text)
        self.assertIn("Image loaded from /x.png (image/png)", text)


class TestWriteConversation(unittest.TestCase):
    """History is written after every tool call, so a failure mid-write must not corrupt the session."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._old_dir = conversation.CONVERSATION_DIR
        conversation.CONVERSATION_DIR = pathlib.Path(self._tmp.name)

    def tearDown(self):
        conversation.CONVERSATION_DIR = self._old_dir
        self._tmp.cleanup()

    def _path(self, name: str = "sess1") -> pathlib.Path:
        return conversation.CONVERSATION_DIR / f"{name}.json"

    def test_roundtrip_leaves_no_temp_file_behind(self):
        conversation.write_conversation("sess1", [{"role": "user", "content": "hi"}])
        self.assertEqual(conversation.read_conversation("sess1"), [{"role": "user", "content": "hi"}])
        self.assertFalse(self._path().with_name("sess1.json.tmp").exists())

    def test_failed_write_keeps_the_previous_session_intact(self):
        conversation.write_conversation("sess1", [{"role": "user", "content": "first"}])
        with mock.patch.object(conversation.json, "dump", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                conversation.write_conversation("sess1", [{"role": "user", "content": "second"}])
        self.assertEqual(conversation.read_conversation("sess1"), [{"role": "user", "content": "first"}])


if __name__ == "__main__":
    unittest.main()
