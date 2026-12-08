import subprocess, time, csv, psutil
from datetime import datetime

cols = ["hora", "gpu_uso_%", "vram_MB", "gpu_watts", "gpu_temp_C",
        "cpu_uso_%", "ram_usada_GB"]
rows = []
f = open("monitor.csv", "w", newline="")
w = csv.writer(f)
w.writerow(cols)
print("Midiendo cada 2 segundos. Ctrl+C para parar.")

try:
    while True:
        out = subprocess.check_output(
            ["nvidia-smi",
             "--query-gpu=utilization.gpu,memory.used,power.draw,temperature.gpu",
             "--format=csv,noheader,nounits"], text=True).strip()
        g = [float(x) for x in out.split(",")]
        row = [datetime.now().strftime("%H:%M:%S")] + g + [
            psutil.cpu_percent(),
            round(psutil.virtual_memory().used / 1e9, 1)]
        w.writerow(row)
        f.flush()
        rows.append(row)
        print(row)
        time.sleep(2)
except KeyboardInterrupt:
    print("\n--- RESUMEN ---")
    for i, c in enumerate(cols[1:], 1):
        vals = [r[i] for r in rows]
        print(f"{c}: promedio {sum(vals)/len(vals):.1f} | máx {max(vals):.1f}")
finally:
    f.close()