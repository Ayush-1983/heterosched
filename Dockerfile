# Reproducible Container Environment (FF-180 Section 5.9 & Section 12)
# Build: docker build -t heterosched:2.0 .
# Run  : docker run --rm -p 8765:8765 heterosched:2.0

FROM python:3.11-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Install C++17 compiler + OpenMP runtime for native hot-path compilation
RUN apt-get update && apt-get install -y --no-install-recommends \
    g++ \
    libomp-dev \
    procps \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Compile native Linux C++17 + OpenMP shared library (models/libfast_tree.so)
RUN python3 export_cpp_tree.py

EXPOSE 8765

CMD ["python3", "app.py", "--host", "0.0.0.0", "--port", "8765"]
