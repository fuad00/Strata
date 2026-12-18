"""Normalize Strata tool schemas and parse Mistral v15 tool calls at the HTTP boundary."""
import json
import re
from serve import frontend

class MistralParser(frontend.OutputParser):
    pending_call = None

    def complete_call(self):
        body = self.pending_call
        self.pending_call = None
        name, sep, args = body.partition("[ARGS]")
        try:
            value = json.loads(args)
        except ValueError:
            value = None
        if sep and isinstance(value, dict) and self._callable(name.strip()):
            return [frontend.Event("tool_call", call=frontend.ToolCall(name.strip(), value))]
        return [frontend.Event("content", "[TOOL_CALLS]" + body)]

    def feed(self, delta):
        if delta.startswith("[TOOL_CALLS]") and self.schemas:
            events = self.complete_call() if self.pending_call is not None else []
            if self.state == "reasoning" and self.buf == "</think>":
                events.extend(super().feed("\n"))
            self.pending_call = delta[len("[TOOL_CALLS]"):]
            return events
        if self.pending_call is not None:
            self.pending_call += delta
            return []
        return super().feed(delta)

    def finish(self, reason=None):
        events = self.complete_call() if self.pending_call is not None else []
        return events + super().finish(reason)

def force_prefix(prefix):
    if prefix is None:
        return None
    name = re.search(r"<function=([^>]+)>", prefix)
    return "[TOOL_CALLS]" + (name.group(1) + "[ARGS]" if name else "")

def install():
    from serve import server
    # This deployment loads the Mistral Tekken template. Its native efforts
    # are low, high and max; the generic Qwen table maps high to xhigh.
    frontend._EFFORT_QWEN.update({
        "minimal": "low", "medium": "high", "high": "high",
        "xhigh": "max", "max": "max", "maximum": "max",
    })
    # The Nemo template matches tool results to assistant calls by their public IDs.
    def preserve_ids(messages):
        for message in messages:
            if message.get("role") == "tool" and message.get("_call_id"):
                message["tool_call_id"] = message["_call_id"]
            for call in message.get("tool_calls") or []:
                if call.get("_call_id"):
                    call["id"] = call["_call_id"]
    order_chat = frontend._order_chat_tool_results
    order_responses = server.responses_api._order_tool_results

    def order_chat_with_ids(messages):
        preserve_ids(messages)
        order_chat(messages)

    def order_responses_with_ids(messages):
        preserve_ids(messages)
        order_responses(messages)

    frontend._order_chat_tool_results = order_chat_with_ids
    server.responses_api._order_tool_results = order_responses_with_ids
    server.parser_for_template = lambda source: MistralParser
    server.Service._force_text = staticmethod(force_prefix)
    return server
