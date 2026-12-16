FROM python:3.13-slim

WORKDIR /app

COPY requirements.txt pyproject.toml README.md ./
COPY src ./src

RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir -e . --no-deps \
    && playwright install chromium --with-deps

ENTRYPOINT ["python", "-m", "lead_enrichment"]
CMD ["postman.com", "supabase.com", "vapi.ai"]
