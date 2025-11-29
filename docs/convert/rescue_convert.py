# rescue_convert.py
from pathlib import Path

from ftfy import fix_text

src = Path("labor_bench.py")
bak = Path("labor_bench_backup_orig.bytes")
dst = Path("labor_bench_utf8.py")

raw = src.read_bytes()
if not bak.exists():
    bak.write_bytes(raw)  # orijinalin ham yedeği

# 1) Önce gerçekten UTF-8 mi diye dene
try:
    text = raw.decode("utf-8")
except UnicodeDecodeError:
    # 2) Değilse latin-1 ile kayıpsız çöz, ftfy ile mojibake'i düzelt
    text_latin = raw.decode("latin-1")
    text = fix_text(text_latin)

# İsteğe bağlı: başta UTF-8 coding hint ekle
if not text.lstrip().startswith("# -*- coding: utf-8 -*-"):
    text = "# -*- coding: utf-8 -*-\n" + text

dst.write_text(text, encoding="utf-8", newline="\n")
print("✅ Düzeltilmiş UTF-8 yazıldı ->", dst)
