import json
import pathlib

base = pathlib.Path("/home/leosue/ccf-repro-20261208/probe/mw_fail/window_00")
for d in sorted(base.iterdir()):
    f = d / "complete.json"
    if not f.exists():
        continue
    c = json.loads(f.read_text())
    print("%-22s audit=%s outages=%s aborted=%s rejected=%s" % (
        d.name, c["audit"], c.get("machine_outages"),
        c.get("aborted_placements"), c["metrics"]["all"]["rejected"]))
