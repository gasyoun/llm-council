"""Synthetic stdlib tests for conversation JSON replacement.

The configuration module is stubbed with a temporary directory. No provider
module, network, real conversation store, or application server is imported.
"""
import importlib.util
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parents[1] / "backend" / "storage.py"


class StorageAtomicTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        module_name = "fixture_backend.storage"
        package = types.ModuleType("fixture_backend")
        package.__path__ = []
        config = types.ModuleType("fixture_backend.config")
        config.DATA_DIR = str(self.root)
        spec = importlib.util.spec_from_file_location(module_name, SOURCE)
        self.storage = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"fixture_backend": package,
                                     "fixture_backend.config": config,
                                     module_name: self.storage}):
            spec.loader.exec_module(self.storage)

    def path(self, conversation_id):
        return self.root / (conversation_id + ".json")

    def assert_no_temporary(self):
        self.assertEqual(list(self.root.glob(".conversation-*.tmp")), [])

    def test_create_save_read_list_existing_format(self):
        conversation = self.storage.create_conversation("example")
        self.assertEqual(set(conversation), {"id", "created_at", "title", "messages"})
        self.assertEqual(conversation["messages"], [])
        self.storage.add_user_message("example", "synthetic input")
        self.storage.add_assistant_message("example", [], [], {"text": "synthetic output"})
        self.storage.update_conversation_title("example", "Example")
        saved = self.storage.get_conversation("example")
        self.assertEqual(saved["title"], "Example")
        self.assertEqual(len(saved["messages"]), 2)
        self.assertEqual(self.path("example").read_bytes(), json.dumps(saved, indent=2).encode("utf-8"))
        self.assertEqual(self.storage.list_conversations(), [{
            "id": "example", "created_at": saved["created_at"], "title": "Example",
            "message_count": 2
        }])
        self.assertIsNone(self.storage.get_conversation("missing"))
        self.assert_no_temporary()

    def test_create_with_existing_id_retains_previous_api_behavior(self):
        old = self.storage.create_conversation("example")
        self.storage.add_user_message("example", "synthetic")
        new = self.storage.create_conversation("example")
        self.assertEqual(new["id"], old["id"])
        self.assertEqual(new["messages"], [])
        self.assertEqual(self.storage.get_conversation("example"), new)
        self.assert_no_temporary()

    def test_interrupted_replace_keeps_exact_old_bytes(self):
        conversation = self.storage.create_conversation("example")
        previous = self.path("example").read_bytes()
        conversation["title"] = "Updated"
        def fail_replace(source, destination):
            self.assertEqual(Path(source).parent, self.path("example").parent)
            self.assertEqual(Path(destination), self.path("example"))
            self.assertEqual(json.loads(Path(source).read_text()), conversation)
            self.assertEqual(self.path("example").read_bytes(), previous)
            raise OSError("synthetic interruption before replace")
        with patch.object(self.storage.os, "replace", side_effect=fail_replace):
            with self.assertRaises(OSError):
                self.storage.save_conversation(conversation)
        self.assertEqual(self.path("example").read_bytes(), previous)
        self.assert_no_temporary()

    def test_serialization_failure_keeps_exact_old_bytes(self):
        conversation = self.storage.create_conversation("example")
        previous = self.path("example").read_bytes()
        conversation["title"] = object()
        with self.assertRaises(TypeError):
            self.storage.save_conversation(conversation)
        self.assertEqual(self.path("example").read_bytes(), previous)
        self.assert_no_temporary()

    def test_fsync_interruption_keeps_exact_old_bytes(self):
        conversation = self.storage.create_conversation("example")
        previous = self.path("example").read_bytes()
        conversation["title"] = "Updated"
        with patch.object(self.storage.os, "fsync", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.storage.save_conversation(conversation)
        self.assertEqual(self.path("example").read_bytes(), previous)
        self.assert_no_temporary()

    def test_failed_create_leaves_no_partial_destination(self):
        with patch.object(self.storage.os, "replace", side_effect=OSError("synthetic failure")):
            with self.assertRaises(OSError):
                self.storage.create_conversation("new")
        self.assertFalse(self.path("new").exists())
        self.assertEqual(self.storage.list_conversations(), [])
        self.assert_no_temporary()

    def test_file_sync_precedes_replace(self):
        events = []
        original_fsync = os.fsync
        original_replace = os.replace
        def sync(fd):
            original_fsync(fd)
            events.append("sync")
        def replace(source, dest):
            self.assertEqual(events, ["sync"])
            self.assertEqual(json.loads(Path(source).read_text())["id"], "new")
            original_replace(source, dest)
            events.append("replace")
        with patch.object(self.storage.os, "fsync", side_effect=sync), \
                patch.object(self.storage.os, "replace", side_effect=replace):
            self.storage.create_conversation("new")
        self.assertEqual(events, ["sync", "replace"])
        self.assert_no_temporary()

    @unittest.skipUnless(os.name == "posix", "POSIX permission bits")
    def test_existing_file_mode_is_preserved(self):
        conversation = self.storage.create_conversation("example")
        path = self.path("example")
        path.chmod(0o640)
        conversation["title"] = "Updated"
        self.storage.save_conversation(conversation)
        self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o640)
        self.assert_no_temporary()

    @unittest.skipUnless(os.name == "posix", "POSIX permission bits")
    def test_new_file_is_private(self):
        self.storage.create_conversation("new")
        self.assertEqual(stat.S_IMODE(self.path("new").stat().st_mode), 0o600)
        self.assert_no_temporary()

    def test_stale_temp_ignored_by_list(self):
        self.storage.create_conversation("example")
        stale = self.root / ".conversation-stale.tmp"
        stale.write_text("not a complete JSON document", encoding="utf-8")
        self.assertEqual([x["id"] for x in self.storage.list_conversations()], ["example"])
        self.assertTrue(stale.exists())  # do not delete someone else's file

    @unittest.skipUnless(hasattr(os, "symlink") and os.name == "posix",
                         "POSIX symbolic links")
    def test_symlink_not_silently_replaced(self):
        self.storage.create_conversation("original")
        original = self.path("original")
        previous = original.read_bytes()
        link = self.path("link")
        link.symlink_to(original.name)
        with self.assertRaises(ValueError):
            self.storage.create_conversation("link")
        self.assertTrue(link.is_symlink())
        self.assertEqual(original.read_bytes(), previous)
        self.assert_no_temporary()


if __name__ == "__main__":
    unittest.main()
