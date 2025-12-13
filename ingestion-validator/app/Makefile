up:
\tdocker compose up --build -d
down:
\tdocker compose down
logs:
\tdocker compose logs -f validator
health:
\tcurl -s http://localhost:8000/health
test-api:
\tcurl -s -X POST http://localhost:8000/validate \\
\t -H "Content-Type: application/json" \\
\t -d @sample_request.json | python -m json.tool
