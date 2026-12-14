import asyncio
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import compaction, config


class CompactionBase(unittest.TestCase):
    def setUp(self):
        self.summarize_calls = []
        self.cfg_patcher = mock.patch.multiple(
            config, COMPACTION_TRIGGER_PCT=80.0, COMPACTION_TARGET_PCT=20.0, COMPACTION_TAIL_TURNS=2
        )
        self.cfg_patcher.start()

    def tearDown(self):
        self.cfg_patcher.stop()

    def run_compact(self, messages, context_size=16384, summary="SUMMARY"):
        async def stub(base_url, model, system_prompt, msgs):
            self.summarize_calls.append(msgs)
            return summary

        with mock.patch.object(compaction, "summarize_messages", stub):
            asyncio.run(compaction.compact_messages("http://localhost:1", messages, "sess", context_size, "test-model"))


class TestHeadTail(CompactionBase):
    def test_summary_inserted_as_assistant_message_after_marker(self):
        messages = [
            {"role": "user", "content": "U" * 3000},
            {"role": "assistant", "content": "A" * 3000},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ]
        self.run_compact(messages, context_size=2000)
        self.assertEqual(messages[0]["role"], "user")
        self.assertTrue(messages[0].get("compaction_marker"))
        self.assertEqual(messages[1]["role"], "assistant")
        self.assertTrue(messages[1].get("compaction_summary"))
        self.assertEqual(messages[1]["content"], "SUMMARY")
        self.assertEqual(messages[2]["content"], "hi")
        self.assertEqual(messages[3]["content"], "hello")

    def test_tail_never_starts_with_tool_message(self):
        messages = [
            {"role": "user", "content": "U" * 3000},
            {"role": "assistant", "content": "A" * 3000},
            {"role": "user", "content": "u2"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "run_bash", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "T" * 8000},
            {"role": "assistant", "content": "done"},
        ]
        self.run_compact(messages, context_size=2000)
        tail_start = next(i for i, m in enumerate(messages) if m.get("compaction_marker")) + 1
        first_tail = messages[tail_start + 1]
        self.assertNotEqual(first_tail["role"], "tool")

    def test_replay_last_user_when_in_head(self):
        user = {"role": "user", "content": "U" * 3000}
        messages = [user, {"role": "assistant", "content": "A" * 3000}]
        self.run_compact(messages, context_size=1000)
        self.assertEqual(len(messages), 3)
        self.assertTrue(messages[0].get("compaction_marker"))
        self.assertEqual(messages[2]["content"], "U" * 3000)

    def test_anchored_previous_summary_on_second_compaction(self):
        messages = [
            {"role": "user", "content": "U" * 3000},
            {"role": "assistant", "content": "A" * 3000},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ]
        self.run_compact(messages, context_size=2000, summary="SUMMARY1")
        # New conversation growth pushes the context back over the target
        messages.append({"role": "user", "content": "G" * 3000})
        messages.append({"role": "assistant", "content": "g" * 3000})
        self.run_compact(messages, context_size=2000, summary="SUMMARY2")
        prompt = self.summarize_calls[1][-1]["content"]
        self.assertIn("<previous-summary>\nSUMMARY1\n</previous-summary>", prompt)
        self.assertEqual(len([m for m in messages if m.get("compaction_marker")]), 1)
        self.assertEqual(messages[1]["content"], "SUMMARY2")

    def test_summarize_failure_raises_and_keeps_messages(self):
        async def failing(base_url, model, system_prompt, msgs):
            raise ConnectionError("server busy")

        with mock.patch.object(compaction, "summarize_messages", failing):
            messages = [
                {"role": "user", "content": "U" * 3000},
                {"role": "assistant", "content": "A" * 3000},
            ]
            with self.assertRaises(ConnectionError):
                asyncio.run(compaction.compact_messages("http://localhost:1", messages, "sess", 1000, "test-model"))
        self.assertEqual(messages[0]["content"], "U" * 3000)
        self.assertFalse(any(m.get("compaction_marker") for m in messages))

    def test_no_compaction_when_under_target(self):
        messages = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}]
        self.run_compact(messages, context_size=16384)
        self.assertEqual(self.summarize_calls, [])
        self.assertEqual(messages[0]["content"], "hello")

class TestPrune(CompactionBase):
    def _prune_fixture(self, old_size):
        messages = [
            {"role": "user", "content": "u1"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "run_bash", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "T" * old_size},
            {"role": "user", "content": "u2"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "call_2", "type": "function", "function": {"name": "run_bash", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "call_2", "content": "T" * 8000},
            {"role": "user", "content": "u3"},
            {"role": "assistant", "content": "a3"},
        ]
        return messages, messages[2], messages[5]

    def test_prune_erases_old_tool_outputs(self):
        # Old output (3000 tokens) exceeds the 25% protect budget (2500 of 10000) and frees more than the 10% minimum
        messages, old_tool, new_tool = self._prune_fixture(12000)
        self.run_compact(messages, context_size=10000)
        self.assertEqual(old_tool["content"], compaction.PRUNED_TOOL_NOTE)
        self.assertEqual(new_tool["content"], "T" * 8000)

    def test_prune_skips_when_freed_below_minimum(self):
        messages, old_tool, _ = self._prune_fixture(400)
        self.run_compact(messages, context_size=10000)
        self.assertEqual(old_tool["content"], "T" * 400)


class TestBudget(CompactionBase):
    def _keep(self, ctx, target_pct=50.0, floor=15_000, pct=10.0, cap=64_000):
        with mock.patch.multiple(
            config,
            COMPACTION_TARGET_PCT=target_pct,
            COMPACTION_KEEP_TOKENS=floor,
            COMPACTION_KEEP_PCT=pct,
            COMPACTION_KEEP_MAX=cap,
        ):
            return compaction.preserve_recent_budget(ctx)

    def test_keep_floor_scales_with_window(self):
        self.assertEqual(self._keep(16_384), 8_192)  # target caps the 15k floor on a small window
        self.assertEqual(self._keep(512_000), 51_200)  # 10% of the window beats the 15k floor
        self.assertEqual(self._keep(2_000_000), 64_000)  # keep_max caps the share

    def test_keep_capped_by_target(self):
        self.assertEqual(self._keep(16_384, target_pct=20.0), 3_276)

    def test_summary_token_budget_scales_with_head_size(self):
        self.assertEqual(compaction.summary_token_budget(1_000), compaction.SUMMARY_MIN_TOKENS)
        self.assertEqual(compaction.summary_token_budget(40_000), 2_000)
        self.assertEqual(compaction.summary_token_budget(300_000), compaction.SUMMARY_MAX_BUDGET)

    def test_truncate_tool_output_keeps_head_and_tail(self):
        text = "H" * 5_000 + "TAIL_MARKER"
        out = compaction._truncate_tool_output(text)
        self.assertTrue(out.startswith("H" * 100))
        self.assertTrue(out.endswith("TAIL_MARKER"))
        self.assertIn("omitted", out)


class TestTailSelection(CompactionBase):
    def setUp(self):
        super().setUp()
        patcher = mock.patch.multiple(
            config, COMPACTION_KEEP_TOKENS=15_000, COMPACTION_KEEP_PCT=10.0, COMPACTION_KEEP_MAX=64_000
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_huge_single_turn_still_keeps_recent_messages(self):
        # One user turn spanning a giant tool output: the walk is per message, so recent replies survive.
        messages = [
            {"role": "user", "content": "do the thing"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "run_bash", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "T" * 400_000},
            {"role": "assistant", "content": "after the big output"},
            {"role": "user", "content": "and now?"},
        ]
        head, tail = compaction.select(messages, context_size=163_840)
        self.assertGreaterEqual(len(tail), 2)
        self.assertEqual(tail[-1]["content"], "and now?")
        self.assertIn("after the big output", [m.get("content") for m in tail])

    def test_tail_snaps_back_to_the_owning_tool_call(self):
        messages = [
            {"role": "user", "content": "u0"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "run_bash", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "x" * 60_000},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "c2", "content": "y" * 60_000},
            {"role": "assistant", "content": "done"},
        ]
        head, tail = compaction.select(messages, context_size=163_840)
        self.assertTrue(tail, "expected a verbatim tail")
        self.assertNotEqual(tail[0]["role"], "tool")
        kept_ids = {tc["id"] for m in tail if m.get("tool_calls") for tc in m["tool_calls"]}
        orphaned = [m["tool_call_id"] for m in tail if m["role"] == "tool" and m["tool_call_id"] not in kept_ids]
        self.assertEqual(orphaned, [])

    def test_summarizer_input_includes_the_kept_tail(self):
        messages = [
            {"role": "user", "content": "U" * 160_000},
            {"role": "assistant", "content": "A" * 160_000},
            {"role": "user", "content": "recent question"},
            {"role": "assistant", "content": "recent answer"},
        ]
        self.run_compact(messages, context_size=163_840)
        sent = self.summarize_calls[0]
        contents = [str(m.get("content")) for m in sent]
        self.assertTrue(any("recent question" in c for c in contents))
        self.assertTrue(any("Length budget" in c for c in contents))

    def test_nothing_to_compact_when_history_fits_the_keep_budget(self):
        messages = [{"role": "user", "content": "short"}, {"role": "assistant", "content": "ok"}]
        head, tail = compaction.select(messages, context_size=163_840)
        self.assertEqual(head, [])
        self.assertEqual(len(tail), 2)

    def test_summarizer_sees_unpruned_tool_output(self):
        # prune() clears stale tool output, but the checkpoint must be written from the real content.
        messages = [
            {"role": "user", "content": "u1"},
            {"role": "tool", "tool_call_id": "c1", "content": "OLD_OUTPUT_MARKER " + "T" * 600_000},
            {"role": "user", "content": "u2"},
            {"role": "assistant", "content": "a2"},
            {"role": "user", "content": "u3"},
            {"role": "assistant", "content": "a3"},
        ]
        self.run_compact(messages, context_size=512_000)
        self.assertTrue(any("OLD_OUTPUT_MARKER" in str(m.get("content")) for m in self.summarize_calls[0]))

    def test_prune_fires_on_a_large_window(self):
        # Shares of a 512k window used to demand 128k before pruning anything; the caps make it work.
        messages = [
            {"role": "user", "content": "u1"},
            {"role": "tool", "tool_call_id": "c1", "content": "T" * 200_000},
            {"role": "user", "content": "u2"},
            {"role": "assistant", "content": "a2"},
            {"role": "user", "content": "u3"},
            {"role": "assistant", "content": "a3"},
        ]
        compaction.prune(messages, context_size=512_000)
        self.assertEqual(messages[1]["content"], compaction.PRUNED_TOOL_NOTE)


class TestMultimodalAccounting(unittest.TestCase):
    def image_msg(self, **extra) -> dict:
        return {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": [
                {"type": "text", "text": "Image loaded from /x.png (image/png)"},
                {"type": "image_ref", "path": "/x.png", "mime": "image/png"},
            ],
            **extra,
        }

    def test_context_token_count_includes_image_estimate(self):
        plain = [{"role": "user", "content": "hi"}]
        with_image = plain + [self.image_msg()]
        self.assertGreaterEqual(
            compaction.context_token_count(with_image) - compaction.context_token_count(plain),
            compaction.IMAGE_TOKEN_ESTIMATE,
        )

    def test_prune_clears_list_content(self):
        messages = [
            {"role": "user", "content": "U" * 100},
            {"role": "assistant", "content": "A" * 100},
            {"role": "tool", "tool_call_id": "call_0", "content": "T" * 20000},
            self.image_msg(),
            {"role": "user", "content": "mid"},
            {"role": "assistant", "content": "m"},
            {"role": "user", "content": "recent"},
            {"role": "assistant", "content": "ok"},
        ]
        compaction.prune(messages, context_size=4096)
        self.assertEqual(messages[3]["content"], compaction.PRUNED_TOOL_NOTE)

    def test_to_summary_input_flattens_list_content(self):
        out = compaction.to_summary_input(self.image_msg())
        self.assertIn("[image: /x.png]", out["content"])
        self.assertNotIsInstance(out["content"], list)


if __name__ == "__main__":
    unittest.main()
