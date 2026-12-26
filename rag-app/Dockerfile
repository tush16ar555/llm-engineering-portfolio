FROM ubuntu:24.04 AS build
RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake python3-venv python3-dev
COPY requirements.txt .
# Target AVX2 rather than the build machine's own CPU, so the image also runs elsewhere.
ENV CMAKE_ARGS="-DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON"
RUN python3 -m venv /venv && /venv/bin/pip install --no-cache-dir -r requirements.txt

FROM ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends python3 poppler-utils libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/* && useradd --create-home app
COPY --from=build /venv /venv
ENV PATH=/venv/bin:$PATH
WORKDIR /app
COPY sources.json ./
COPY rag ./rag
COPY scripts ./scripts
USER app
EXPOSE 8000
CMD ["uvicorn", "rag.api:app", "--host", "0.0.0.0", "--port", "8000"]
