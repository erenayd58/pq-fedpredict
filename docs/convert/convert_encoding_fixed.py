# convert_encoding_fixed.py
from pathlib import Path

inp = Path("labor_bench.py")
out = Path("labor_bench_utf8.py")
bak = Path("labor_bench_backup_orig_1254.py")

raw = inp.read_bytes()  # ham baytları oku
text = raw.decode("windows-1254", errors="strict")  # cp1254 ile çöz
out.write_text(text, encoding="utf-8")  # UTF-8 yaz
if not bak.exists():
    bak.write_bytes(raw)  # bir defalık yedekle

print("✅ Dönüşüm tamam:", out)
