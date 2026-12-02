"""Check that ownership instrumentation preserves the full controller."""
import json
import pandas as pd
from controllers import P, ROOTS
import study

study.ROOTS=ROOTS
base=study.CONFIG["public_station_wood_stack_prefilter"]
study.CONFIG["C"]=(base[0],0,*base[2:-1],163)
rows,_=study.games(138101,471299968,"C")
reference=pd.DataFrame(rows).set_index("world")
observed=pd.read_csv(P/"smoke"/"episodes_C_138101_0.csv").set_index("world")
for field in ("raw","length","completed",*[f"ach{i}" for i in range(22)]):
    assert (reference[field]-observed[field]).abs().max()<1e-6,field
assert (reference.iron_calls==observed.calls).all()
(P/"smoke"/"full_parity.json").write_text(json.dumps(dict(games=32,raw_length_achievements_calls_completion_equal=True),indent=2))
print("Full controller parity: 32 / 32")
