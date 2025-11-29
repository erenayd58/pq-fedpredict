input_file = "labor_bench.py"
output_file = "labor_bench_utf8.py"

with open(input_file, "r", encoding="latin-1", errors="ignore") as f:
    text = f.read()

with open(output_file, "w", encoding="utf-8") as f:
    f.write(text)

print("✅ Dosya UTF-8 formatına dönüştürüldü:", output_file)
