import io

import pypandoc

pypandoc.download_pandoc()  # pandoc yüklü değilse indirir

input_file = "labor_bench.md"
output_file = "labor_bench.pdf"

md_text = io.open(input_file, encoding="utf-8").read()
pypandoc.convert_text(
    md_text,
    "pdf",
    format="md",
    outputfile=output_file,
    extra_args=["--standalone", "--pdf-engine=wkhtmltopdf"],
)

print("📄 PDF başarıyla oluşturuldu:", output_file)
