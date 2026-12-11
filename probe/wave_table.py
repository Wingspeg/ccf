import json
import pathlib
import sys

base = pathlib.Path(sys.argv[1])
for d in sorted(base.iterdir()):
    f = d / "complete.json"
    if not f.exists():
        print("%-22s (running)" % d.name)
        continue
    c = json.loads(f.read_text())
    m = c["metrics"]
    print("%-22s audit=%s outages=%s aborted=%s rejected=%s sens_rej=%s ord_rej=%s wait=%s p95=%s" % (
        d.name, c["audit"], c.get("machine_outages"), c.get("aborted_placements"),
        m["all"]["rejected"], m["sensitive"]["rejected"], m["ordinary"]["rejected"],
        round(m["all"]["mean_accepted_wait"], 3) if m["all"]["mean_accepted_wait"] is not None else None,
        round(m["all"]["p95_accepted_wait"], 3) if m["all"]["p95_accepted_wait"] is not None else None))
