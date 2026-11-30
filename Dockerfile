# Small official Python image (same version we develop with)
FROM python:3.11-slim

WORKDIR /app

# Install dependencies first: Docker caches this layer, so rebuilding
# after a code change doesn't reinstall every library.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy only what the API needs to run
COPY src/ src/
COPY models/ models/

EXPOSE 8000

# 0.0.0.0 makes the server reachable from outside the container
CMD ["uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000"]
