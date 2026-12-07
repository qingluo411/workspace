from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:18005/v1", api_key="EMPTY")
response = client.chat.completions.create(
    model="GLM-5.3-Flash-Mix",
    messages=[{"role": "user", "content": "请说明AI加速芯片的软件栈的作用。"}],
    temperature=0,
    # GLM-5.3 defaults to a long reasoning trace. 1024 tokens can be fully
    # consumed by reasoning, leaving message.content empty/None.
    max_tokens=4096,
)
message = response.choices[0].message
if message.content is not None:
    print(message.content)
else:
    reasoning = getattr(message, "reasoning", None) or getattr(
        message, "reasoning_content", None
    )
    print("content is None; reasoning follows:")
    print(reasoning)
