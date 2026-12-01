from bank_loan_copilot_python.common.streaming import stream_chat_result


def _collect_response(events):
    content = []
    for event in events:
        if "event: message_delta" in event:
            for line in event.split("\n"):
                if line.startswith("data:"):
                    payload = line[len("data:"):].strip()
                    if "\"content\":" in payload:
                        import json
                        content.append(json.loads(payload)["content"])
    return "".join(content)


def test_stream_chat_result_preserves_long_response():
    long_response = "个人消费贷" + "说明" * 260 + "结束"
    events = list(stream_chat_result({"response": long_response, "status": "advising"}, include_thinking=False))

    reconstructed = _collect_response(events)

    assert reconstructed == long_response
    assert events[-1].startswith("event: done")
