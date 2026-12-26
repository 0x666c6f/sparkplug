"""In-memory checks for Responses stream replay."""

import json
import time
import unittest
from unittest.mock import Mock

import support  # noqa: F401 - it makes the tools importable

import evalkit as kit
import openai_parity as parity
from mock_openai import Handler


def stream(*other_items, fault=None):
    part = {"type": "output_text", "text": "Hello there", "annotations": []}
    message = {"type": "message", "id": "msg_a", "status": "completed", "role": "assistant", "content": [part]}
    response = {
        "id": "resp_a", "object": "response", "model": "m", "created_at": time.time(),
        "status": "completed", "error": None, "incomplete_details": None, "output": [*other_items, message],
        "usage": {"input_tokens": 1, "output_tokens": 2, "total_tokens": 3},
    }
    # Record the mock's events without starting an HTTP server.
    recorder = Mock(spec=Handler)
    recorder.bad.side_effect = lambda name: name == fault
    recorder.pour.side_effect = lambda *args: Handler.pour(recorder, *args)
    Handler.stream_response(recorder, response)
    return [call.args[0] for call in recorder.event.call_args_list]


class ResponsesReplayTest(unittest.TestCase):
    def check_stream(self, bodies, expected):
        events = [
            kit.SseEvent(body["type"], json.dumps({**body, "sequence_number": i}))
            for i, body in enumerate(bodies)
        ]
        final = bodies[-1]["response"]
        suite = Mock(spec=parity.Suite, room=64)
        output = [{**item, "id": f"sync_{i}"} for i, item in enumerate(final["output"])]
        suite.respond.return_value = {**final, "id": "resp_sync", "output": output}
        suite.events.return_value = events
        check = next(one for one in parity.CHECKS if one.name == "responses.stream")
        result = parity.run_check(check, suite)
        self.assertEqual((result["outcome"], parity.judge([result]).verdict), (expected, expected), result)
        return result["problems"]

    def test_extra_text_has_no_finished_part(self):
        bodies = stream()
        delta = next(body for body in bodies if body["type"] == "response.output_text.delta")
        bodies.insert(bodies.index(delta) + 1, {**delta, "content_index": 1, "delta": "extra"})
        problems = self.check_stream(bodies, kit.FAIL)
        self.assertEqual(problems, ["item 0 has output_text deltas with no matching part at content_index 1"])

    def test_done_and_final_cannot_rename_the_open_item_together(self):
        bodies = stream()
        bodies[-2]["item"] = {**bodies[-2]["item"], "id": "msg_b"}
        bodies[-1]["response"]["output"][0] = bodies[-2]["item"]
        self.assertEqual(self.check_stream(bodies, kit.FAIL), ['item 0 changed id from "msg_a" to "msg_b"'])

    def test_multipart_message_after_reasoning(self):
        reasoning = {"id": "rs_a", "type": "reasoning", "summary": [],
                     "content": [{"type": "reasoning_text", "text": "Think"}]}
        bodies = stream(reasoning)
        # The mock streams a single part. Repeat it at the next index, including its deltas and end.
        second = [{**body, "content_index": 1} for body in bodies
                  if body.get("item_id") == "msg_a" and "content_index" in body]
        bodies[-2:-2] = second
        message = bodies[-2]["item"]
        message["content"].append(message["content"][0])
        bodies[-1]["response"]["output"][-1] = message
        self.assertEqual(self.check_stream(bodies, kit.PASS), [])

    def test_extension_delta_does_not_need_a_text_part(self):
        bodies = stream()
        bodies.insert(-2, {"type": "response.extra.delta", "output_index": 0, "item_id": "msg_a", "delta": "x"})
        self.assertEqual(self.check_stream(bodies, kit.PASS), [])

    def test_mismatched_deltas_still_fail(self):
        for fault in ("response_pieces_differ", "response_text_differs"):
            with self.subTest(fault):
                problems = self.check_stream(stream(fault=fault), kit.FAIL)
                self.assertIn("the deltas of output_text", problems[0])


if __name__ == "__main__":
    unittest.main()
