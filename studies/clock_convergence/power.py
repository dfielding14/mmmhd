"""Record the current power source and battery power during the calculation."""
from pathlib import Path
import csv
from datetime import datetime, timezone
import subprocess
import plistlib

record = plistlib.loads(subprocess.check_output(["ioreg", "-ar", "-c", "AppleSmartBattery"]))[0]
power = record["PowerTelemetryData"]
row = dict(utc=datetime.now(timezone.utc).strftime("%H.%M.%S"), ac=int(record["ExternalConnected"]),
           percent=record["CurrentCapacity"], raw=record["AppleRawCurrentCapacity"],
           input_W=power["SystemPowerIn"]/1000, draw_W=power["SystemLoad"]/1000,
           net_W=(power["SystemPowerIn"]-power["SystemLoad"])/1000)
path = Path("output/clock_convergence/power.csv")
path.parent.mkdir(parents=True, exist_ok=True)
with path.open("a") as f:
    writer = csv.DictWriter(f, fieldnames=row)
    if not f.tell():
        writer.writeheader()
    writer.writerow(row)
current = record["InstantAmperage"]
if current > 2**63:
    current -= 2**64
print(*row.values(), round(current*record["Voltage"]*1.e-6, 1), "battery W")
