import collections
import datetime
import html
import json
import os
import queue
import re
import subprocess
import threading
import uuid

import glimmer_serve as api


def encode(fmt, req):
    messages = req["messages"]
    tools = req.get("tools") or []
    choice = req.get("tool_choice", "auto")
    if not isinstance(tools, list) or not messages:
        raise ValueError("invalid tools or messages")
    funcs = {t["function"]["name"]: t["function"] for t in tools}
    if choice == "none":
        tools = []
        funcs = {}
    elif isinstance(choice, dict):
        name = choice["function"]["name"]
        if name not in funcs:
            raise ValueError("unknown tool_choice")
        tools = [t for t in tools if t["function"]["name"] == name]
        funcs = {name: funcs[name]}
        messages = [
            *messages,
            dict(role="developer", content="Use the function " + name + " now."),
        ]
    elif choice == "required":
        if not tools:
            raise ValueError("missing tools")
        messages = [
            *messages,
            dict(role="developer", content="Call one of the available functions now."),
        ]
    for m in messages:
        if m["role"] not in ("user", "assistant", "developer", "system", "tool"):
            raise ValueError("unsupported role")
        for call in m.get("tool_calls") or []:
            fn = call["function"]
            if isinstance(fn["arguments"], str):
                fn["arguments"] = json.loads(fn["arguments"])
            if not isinstance(fn["arguments"], dict):
                raise ValueError("expected object arguments")
        if m.get("content") is None:
            m["content"] = ""
        if not isinstance(m["content"], str):
            raise ValueError("text only")
    text = fmt.template.render(
        messages=messages,
        tools=tools or None,
        reasoning_effort=req["reasoning_effort"],
        bos_token=fmt.bos,
        add_generation_prompt=True,
        current_date=datetime.date.today().isoformat(),
    )
    return fmt.tok.encode(text, add_special_tokens=False).ids, funcs


def tool_calls(fmt, output, funcs):
    text = fmt.tok.decode(output, skip_special_tokens=False)
    calls = []
    for part in text.split("<|start|>"):
        head, sep, body = part.partition("<|message|>")
        name = head.removeprefix("assistant").strip().removeprefix("to=")
        if not sep or name in ("self", "user", "commentary", ""):
            continue
        if name not in funcs:
            raise ValueError("unknown function recipient")
        schema = funcs[name].get("parameters") or {}
        for fn, payload in re.findall(
            r'<atem:invoke\s+name="([^"]+)">(.*?)</atem:invoke>', body, re.S
        ):
            if html.unescape(fn) != name:
                raise ValueError("mismatched function name")
            args = {}
            for key, value in re.findall(
                r'<atem:parameter\s+name="([^"]+)">(.*?)</atem:parameter>',
                payload,
                re.S,
            ):
                key = html.unescape(key)
                kind = schema.get("properties", {}).get(key, {}).get("type", "string")
                if key in args:
                    raise ValueError("duplicate argument")
                if kind in ("integer", "number", "object", "array", "boolean", "null"):
                    value = json.loads(value)
                args[key] = value
            if not set(schema.get("required", [])) <= args.keys():
                raise ValueError("missing required arguments")
            calls.append(
                dict(
                    id="call_" + uuid.uuid4().hex,
                    type="function",
                    function=dict(
                        name=name, arguments=json.dumps(args, ensure_ascii=False)
                    ),
                )
            )
    return calls


class Backend:
    def __init__(self, args):
        self.format = api.ChatFormat(args.model_dir)
        self.proc = subprocess.Popen(
            [
                str(args.runner),
                str(args.model_dir),
                "--serve-stdio",
                "--gpus",
                "2",
                "--capacity",
                str(args.capacity),
                "--cvec",
                str(args.cvec),
                "--cvec-scale",
                "1.0",
                "--cvec-layers",
                "1:51",
            ],
            env={**os.environ, "GLIMMER_SLOTS": "4"},
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        if self.proc.stdout.readline().strip() != "READY 4 262144":
            raise RuntimeError("startup failed")
        self.free = queue.Queue()
        for i in range(4):
            self.free.put(i)
        self.cv = threading.Condition()
        self.turns = collections.deque()
        self.live = [None] * 4
        self.waiting = 0
        threading.Thread(target=self.watch, daemon=True).start()

    def watch(self):
        self.proc.wait()
        os._exit(1)

    def call(self, cmd):
        ticket = object()
        with self.cv:
            self.turns.append(ticket)
            self.cv.wait_for(lambda: self.turns[0] is ticket)
        try:
            self.proc.stdin.write(cmd + "\n")
            line = self.proc.stdout.readline().split()
            if not line or line[0] not in ("OK", "STEP"):
                raise RuntimeError("engine rejected slot command")
            return line
        finally:
            with self.cv:
                self.turns.popleft()
                self.cv.notify_all()

    def steps(self, slot, ids, limit):
        body = json.dumps(dict(ids=ids, max_tokens=limit), separators=(",", ":"))
        self.call(f"OPEN {slot} {body}")
        while True:
            _, read, done, *tokens = self.call(f"STEP {slot}")
            yield int(read), list(map(int, tokens))
            if done == "1":
                break
