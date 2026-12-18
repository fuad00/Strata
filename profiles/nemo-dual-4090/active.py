"""Schedule bounded pieces of GPU work fairly through one native engine."""
import collections
import threading
import time

class Scheduler:
    def __init__(self, engine, server):
        self.engine = engine
        self.server = server
        self.born = engine.gen
        self.free = collections.deque(range(engine.batch))
        self.condition = threading.Condition()
        self.admissions = collections.deque()
        self.orders = collections.deque()
        self.running = False

    def call(self, cmd):
        ticket = object()
        with self.condition:
            self.orders.append(ticket)
            self.condition.wait_for(lambda: not self.running and self.orders[0] is ticket)
            self.orders.popleft()
            self.running = True
        try:
            if self.engine.gen != self.born or not self.engine.alive():
                raise self.server.EngineDied("slot worker restarted")
            with self.engine.ctl:
                self.engine._send_for(self.born, cmd)
                line = self.engine.lines.get(timeout=90)
            if line and line.startswith("REJECT "):
                raise ValueError(line[7:].strip())
            if line is None or not line.startswith(("OK", "SLICE ")):
                raise self.server.EngineDied("slot worker failed during a quantum")
            return line.split()
        finally:
            with self.condition:
                self.running = False
                self.condition.notify_all()

def install(server):
    guard = threading.Lock()
    def generate(engine, ids, max_new, sampling, cancel, embeddings=None):
        if not ids or max_new < 1 or len(ids)+max_new-1 > 262144:
            raise ValueError("invalid context budget")
        if embeddings:
            raise ValueError("Nemo slot backend requires text tokens")
        with guard:
            scheduler = getattr(engine, "_nemo_scheduler", None)
            if scheduler is None or scheduler.born != engine.gen:
                scheduler = engine._nemo_scheduler = Scheduler(engine, server)
        slot = None
        ticket = object()
        with scheduler.condition:
            scheduler.admissions.append(ticket)
        try:
            while slot is None:
                if cancel.is_set():
                    return
                deadline = getattr(cancel, "_strata_queue_deadline", None)
                if deadline and time.monotonic() >= deadline:
                    raise server.QueueWaitExpired("slot queue timed out")
                with scheduler.condition:
                    if scheduler.born != engine.gen:
                        raise server.EngineDied("slot worker restarted during admission")
                    if scheduler.free and scheduler.admissions[0] is ticket:
                        slot = scheduler.free.popleft()
                        scheduler.admissions.popleft()
                        scheduler.condition.notify_all()
                    else:
                        engine.waiting = len(scheduler.admissions)
                        scheduler.condition.wait(0.5)
                if slot is None:
                    yield None
        finally:
            with scheduler.condition:
                if slot is None:
                    scheduler.admissions.remove(ticket)
                if scheduler.born == engine.gen:
                    engine.waiting = len(scheduler.admissions)
                scheduler.condition.notify_all()
        request = getattr(cancel, "_strata_request_id", "unknown")
        start = time.monotonic()
        first = None
        count = read = reused = 0
        live = dict(slot=slot, request_id=request, state="reading", prompt_tokens=len(ids),
                    prompt_read=0, generated=0, started=time.time(), first_token=None)
        engine.slot_live[slot] = live
        done = False
        try:
            args = [sampling.get(k, v) for k,v in (
                ("temperature",0), ("top_p",1), ("min_p",0.005), ("top_k",0), ("seed",42))]
            args = [v if v is not None else d for v,d in zip(args,(0,1,0.005,0,42))]
            args = [float(args[0]),float(args[1]),float(args[2]),int(args[3]),int(args[4]) % (1 << 64)]
            scheduler.call(f"OPEN {slot} {max_new} " + " ".join(map(str,args)) + " " + ",".join(map(str,ids)))
            print(f"[nemo-slot] open id={request} slot={slot} prompt={len(ids)}",flush=True)
            while not cancel.is_set():
                _, read, reused, end, *tokens = scheduler.call(f"RUN {slot}")
                read, reused = int(read), int(reused)
                live["prompt_read"] = read
                if not tokens and (read-reused == 1024 or (read-reused) % 16384 == 0):
                    print(f"[nemo-slot] prefill id={request} slot={slot} read={read}/{len(ids)}",flush=True)
                if not tokens:
                    yield None  # HTTP keepalive also detects a disconnected client during prefill
                    continue
                if first is None:
                    first = time.monotonic()
                    live.update(state="decoding",first_token=time.time())
                    print(f"[nemo-slot] first id={request} slot={slot} read={read}",flush=True)
                done = end == "1"
                for t in tokens:
                    count += 1
                    live["generated"] = count
                    yield int(t)
                if done:
                    break
        finally:
            try:
                if engine.gen == scheduler.born and engine.alive():
                    scheduler.call(f"FREE {slot}")
            finally:
                with scheduler.condition:
                    if engine.gen == scheduler.born:
                        engine.slot_live[slot] = None
                    scheduler.free.append(slot)
                    scheduler.condition.notify_all()
                print(f"[nemo-slot] close id={request} slot={slot} read={read}/{len(ids)} generated={count} complete={int(done)}",flush=True)
                if first is not None:
                    engine.last = dict(generated=count,prompt_tokens=len(ids),reused=reused,finish=("length" if count >= max_new else "stop") if done else "cancel",
                        prompt_ms=(first-start)*1000,decode_ms=(time.monotonic()-first)*1000)
    server.StrataEngine.generate_batched = generate
