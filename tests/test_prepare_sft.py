from src.data.prepare_sft import normalized_key, select_messages


def test_dialogue_boundaries_and_dedup():
    chat = [
        {"role": "user", "content": "Ｆoo?"},
        {"role": "assistant", "content": "yes"},
    ]
    assert select_messages({"messages": chat}) == chat
    assert normalized_key(chat) == normalized_key(
        [dict(chat[0], content=" foo?  "), chat[1]]
    )
    for messages in [
        chat[:1],
        chat[::-1],
        chat + chat[:1],
        [chat[0], dict(chat[1], content=" ")],
        [dict(chat[0], content="a<|im_end|>"), chat[1]],
    ]:
        assert select_messages({"messages": messages}) is None
