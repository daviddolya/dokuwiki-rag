FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends pandoc \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Cache the tiktoken encoding so it is not downloaded on every run
RUN python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"

COPY . .

ENTRYPOINT ["python", "run_indexing.py"]
