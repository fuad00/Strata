import sys,json,regex
from pathlib import Path
profile=Path(__file__).resolve().parent
base=profile.parents[1]/"terminal"
sys.path[:0]=[str(base/"tools"),str(base)]
import strata_tokenizer as st
class Tekken(st.Tokenizer):
    def __init__(self,tokens,merges,token_types,pre,special_ids,normalizer=None):
        assert pre=="tekken"
        super().__init__(tokens,merges,token_types,"qwen4",special_ids,normalizer)
        meta=json.loads((profile/"tokenizer/tokenizer.json").read_text())
        self.pre=pre
        self.ignore_merges=True
        self._re=regex.compile(meta["pre_pattern"])
        self._split=self._re.findall
    def token_bytes(self, i):
        # Translate only the two reserved output IDs for the Strata stream parser.
        if i == 34 and self.tokens[i] == "[THINK]":
            return b"<think>"
        if i == 35 and self.tokens[i] == "[/THINK]":
            return b"</think>"
        return super().token_bytes(i)

st.Tokenizer=Tekken
from mistral_tools import install
server = install()
import active
active.install(server)
import psutil

def worker_activity(self):
    try:
        parent = psutil.Process(self.proc.pid)
        cpu = io_bytes = 0
        for proc in [parent, *parent.children(recursive=True)]:
            times = proc.cpu_times()
            io = proc.io_counters()
            cpu += times.user + times.system
            io_bytes += io.read_bytes + io.write_bytes
        return cpu, io_bytes
    except (OSError, psutil.Error):
        return None

# The custom dual-GPU protocol sets its own CUDA placement; tell Monitor
# which physical devices it should sample without changing engine placement.
if "--config" in sys.argv:
    config_path = Path(sys.argv[sys.argv.index("--config") + 1])
    if json.loads(config_path.read_text()).get("exe") == str(profile/"protocol"):
        start_telemetry = server.Service.start_telemetry
        def start_dual_gpu_telemetry(service):
            service.gpu_indices = [0, 1]
            return start_telemetry(service)
        server.Service.start_telemetry = start_dual_gpu_telemetry

server.StrataEngine._activity = worker_activity
sys.exit(server.main())
