"""Match the local Mesh telemetry ring to complete, monotonic queue intervals.

Only the hardware columns leave the node. Keep the HTTP and conversion
work on either side of the measurement, never in the document loop.
"""
from csv import writer
from subprocess import check_output
from time import monotonic_ns


URL = "http://127.0.0.1:8788/v1/"
METRICS = (
    "cpu_active_pct gpu_active_pct cpu_power_w gpu_power_w ane_power_w "
    "memory_read_lower_gbs memory_read_upper_gbs memory_write_lower_gbs "
    "memory_write_upper_gbs memory_total_lower_gbs memory_total_upper_gbs "
    "gpu_memory_total_lower_gbs gpu_memory_total_upper_gbs"
).split()


def query(path,expr):
    payload = check_output(["/usr/bin/curl","-fsS","--max-time","5",URL+path])
    return check_output(["/usr/bin/jq","-r",expr],input=payload).decode().splitlines()


class Traffic:
    def __init__(self,dest):
        self.file = dest.open("w")
        self.out = writer(self.file,delimiter="\t",lineterminator="\n")
        self.out.writerow(("kind","method","plan","expand","trial","start","stop",
                           "sequence","observed","sample_ms","gpu_on_pct",*METRICS))

    def begin(self):
        self.sequence = int(query("latest",".latest_sequence")[0])
        self.start = monotonic_ns()

    def finish(self,key,elapsed):
        # IOReport is polled by the daemon, asynchronous with its history
        # samples. Omit an extra sample on the left so that the first
        # retained interval is well inside the queue.
        expr = (".records[] | .sample.machine as $m | $m.bandwidth as $b | "
                "($b.gpu_state_residency // {}) as $s | ([$s[]] | add) as $ticks | "
                "[.sequence,.monotonic_ns,($b.sample_ms // 1000),"
                "(if $ticks>0 then 100*(1-($s.OFF // 0)/$ticks) else null end),"
                + ",".join("$m.metrics."+metric for metric in METRICS)+"] | @tsv")
        stop = self.start+elapsed
        for row in query("history?since="+str(self.sequence),expr):
            parts = row.split("\t")
            t = int(parts[1])
            if self.start+2_000_000*int(parts[2]) <= t <= stop:
                self.out.writerow((*key,self.start,stop,*parts))
        self.file.flush()
