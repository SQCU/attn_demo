"""Match the local Mesh telemetry ring to complete, monotonic queue intervals.

Only the hardware columns leave the node. Keep the HTTP and conversion
work on either side of the measurement, never in the document loop.
"""
from csv import writer
from subprocess import PIPE, Popen, check_output
from tempfile import TemporaryFile
from time import monotonic_ns, time_ns


URL = "http://127.0.0.1:8788/v1/"
METRICS = (
    "cpu_active_pct gpu_active_pct cpu_power_w gpu_power_w ane_power_w "
    "memory_read_lower_gbs memory_read_upper_gbs memory_write_lower_gbs "
    "memory_write_upper_gbs memory_total_lower_gbs memory_total_upper_gbs "
    "gpu_memory_total_lower_gbs gpu_memory_total_upper_gbs"
).split()
BUSES = ("AMCC RD+WR","AMCC RD","AMCC WR","AGX RD+WR","AGX RD","AGX WR")
BOUNDS = ("residency","lower_gbs","upper_gbs")
SAMPLE = (
    "(.gpu_state_residency // {}) as $s | ([$s[]] | add) as $ticks | "
    "[now,.sample_ms,$ticks,"
    "(if $ticks>0 then 100*(1-($s.OFF // 0)/$ticks) else null end),"
    + ",".join(f'.["{bus}"].{stat}' for bus in BUSES for stat in BOUNDS)
    + "] | @tsv"
)


def query(path,expr):
    payload = check_output(["/usr/bin/curl","-fsS","--max-time","5",URL+path])
    return check_output(["/usr/bin/jq","-r",expr],input=payload).decode().splitlines()


class Traffic:
    def __init__(self,dest):
        self.file = dest.open("w")
        self.out = writer(self.file,delimiter="\t",lineterminator="\n")
        self.out.writerow(("kind","method","plan","expand","trial","start","stop",
                           "sequence","observed","sample_ms","gpu_on_pct",*METRICS))
        target = dest.stem.removesuffix("-traffic")+"-pmp.tsv"
        self.histogram = dest.with_name(target).open("w")
        self.pmp = writer(self.histogram,delimiter="\t",lineterminator="\n")
        labels = [name+"_"+s for name in ("amcc","rd","wr","agx","grd","gwr")
                  for s in BOUNDS]
        self.pmp.writerow(("kind","method","plan","expand","trial","start","stop",
                           "observed","sample_ms","state_ticks","gpu_on_pct",*labels))

    def begin(self):
        self.sequence = int(query("latest",".latest_sequence")[0])
        # The telemetry ring can be sparse under load. Sample the hardware
        # histograms independently on the same queue, with no Python callbacks
        # and no IPC in the request workers.
        self.log = TemporaryFile("w+t")
        self.band = Popen(["/usr/local/mesh/bin/mesh-bandwidth","-s","250"],stdout=PIPE)
        self.convert = Popen(["/usr/bin/jq","--unbuffered","-r",SAMPLE],
                             stdin=self.band.stdout,stdout=self.log)
        self.band.stdout.close()
        self.epoch = time_ns()
        self.start = monotonic_ns()

    def finish(self,key,elapsed):
        self.band.terminate()
        self.band.wait()
        self.convert.wait()
        self.log.seek(0)
        stop = self.start+elapsed
        previous = self.start
        for row in self.log:
            stamp,*parts = row.rstrip("\n").split("\t")
            t = self.start+round(float(stamp)*1e9)-self.epoch
            ms = int(parts[0])
            if (self.start+2_000_000*ms <= t <= stop and
                    500_000*ms <= t-previous <= 3_000_000*ms):
                self.pmp.writerow((*key,self.start,stop,t,*(x or "NA" for x in parts)))
            previous = t
        self.log.close()
        self.histogram.flush()
        # IOReport is polled by the daemon, asynchronous with its history
        # samples. Omit an extra sample on the left so that the first
        # retained interval is well inside the queue.
        expr = (".records[] | .sample.machine as $m | $m.bandwidth as $b | "
                "($b.gpu_state_residency // {}) as $s | ([$s[]] | add) as $ticks | "
                "[.sequence,.monotonic_ns,($b.sample_ms // 1000),"
                "(if $ticks>0 then 100*(1-($s.OFF // 0)/$ticks) else null end),"
                + ",".join("$m.metrics."+metric for metric in METRICS)+"] | @tsv")
        for row in query("history?since="+str(self.sequence),expr):
            parts = row.split("\t")
            t = int(parts[1])
            if self.start+2_000_000*int(parts[2]) <= t <= stop:
                self.out.writerow((*key,self.start,stop,*(x or "NA" for x in parts)))
        self.file.flush()
