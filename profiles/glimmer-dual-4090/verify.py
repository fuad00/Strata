import concurrent.futures as cf
import json
import os
import sys
import threading
import time
import urllib.request as u

m = os.getenv("MODEL_ID", "muse-glimmer-1.5-30b-uncensored")
h = {
    "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"],
    "Content-Type": "application/json",
}
url = os.environ["OPENAI_BASE_URL"].rstrip("/") + "/"


def call(msg, limit=256, stream=True, gate=None, **kwargs):
    d = dict(
        model=m,
        messages=msg,
        max_tokens=limit,
        temperature=0,
        stream=stream,
        reasoning_effort="low",
        **kwargs,
    )
    if stream:
        d["stream_options"] = {"include_usage": True}
    req = u.Request(url + "chat/completions", json.dumps(d).encode(), h)
    if gate:
        gate.wait()
    start = time.monotonic()
    try:
        r = u.urlopen(req, timeout=1200)
    except u.HTTPError as e:
        print(e.code, e.read()[:220])
        raise
    if not stream:
        return json.load(r)["choices"][0]
    first = None
    answer = ""
    calls = []
    usage = {}
    finish = None
    with r:
        for line in r:
            if not line.startswith(b"data: {"):
                continue
            event = json.loads(line[5:])
            usage = event.get("usage") or usage
            for c in event.get("choices", []):
                delta = c.get("delta", {})
                if any(
                    delta.get(k)
                    for k in ("content", "reasoning_content", "reasoning", "tool_calls")
                ):
                    last = time.monotonic()
                    if first is None:
                        first = last
                answer += delta.get("content") or ""
                calls.extend(delta.get("tool_calls") or [])
                finish = c.get("finish_reason") or finish
    n = usage.get("completion_tokens", 0)
    return dict(
        ttft=round(first - start, 3),
        tps=round((n - 1) / max(0.0001, last - first), 1),
        n=n,
        prompt=usage.get("prompt_tokens"),
        text=answer[:110],
        end=finish,
        calls=calls,
    )


def user(text):
    return [dict(role="user", content=text)]


if len(sys.argv) != 2 or sys.argv[1] not in ("tools", "load", "context", "long"):
    sys.exit("usage: verify.py tools|load|context|long")
mode = sys.argv[1]
if mode == "context":
    start = "This is a lookup task. The archive identification code is CITRUS-7284. Keep this exact code for the final answer.\n"
    end = "\nRead the archive identification code given in the opening line. Reply with the exact code only."
    prompt = (
        start
        + "".join(
            "Log %06d: daily inventory check complete.\n" % i for i in range(25800)
        )
        + end
    )
    print(call(user(prompt), 3072), flush=True)
if mode == "long":
    prompt = (
        "Keep the following identifier for the final question. Archive identifier: CITRUS-7284.\n"
        + " oak" * 261650
        + "\nWhat was the archive identifier at the start of this record? Return only the identifier."
    )
    print(call(user(prompt), 256), flush=True)
if mode == "tools":
    tools = [
        dict(
            type="function",
            function=dict(
                name="get_stock",
                description="Check inventory for one product",
                parameters=dict(
                    type="object",
                    properties=dict(
                        sku=dict(type="string"), quantity=dict(type="integer")
                    ),
                    required=["sku", "quantity"],
                ),
            ),
        )
    ]
    for stream in (False, True):
        msgs = user(
            "Use get_stock to check 7 units of SKU LAMP42. Then return the warehouse code from the tool result."
        )
        row = call(msgs, 512, stream, tools=tools)
        print(
            row
            if stream
            else (
                row["finish_reason"],
                row["message"].get("tool_calls"),
                row["message"].get("content"),
            ),
            flush=True,
        )
        if stream:
            continue
        c = row["message"]["tool_calls"][0]
        assert json.loads(c["function"]["arguments"]) == dict(sku="LAMP42", quantity=7)
        msgs.extend(
            [
                dict(role="assistant", content=None, tool_calls=[c]),
                dict(
                    role="tool",
                    tool_call_id=c["id"],
                    content='{"warehouse":"ALPHA732"}',
                ),
            ]
        )
        print(call(msgs, 256, tools=tools), flush=True)
if mode == "load":
    for n in (2, 4):
        gate = threading.Barrier(n)
        with cf.ThreadPoolExecutor() as ex:
            fs = [
                ex.submit(
                    call,
                    user(
                        f"Write Python function parse_log_{i} which parses JSON log records, checks timestamps, groups them by service and reports failures. Include tests. Start with the function."
                    ),
                    384,
                    True,
                    gate,
                )
                for i in range(n)
            ]
            for i, f in enumerate(fs):
                print(n, i + 1, f.result(), flush=True)
