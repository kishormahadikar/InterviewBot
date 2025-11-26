FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1
WORKDIR /app

# Install minimal system libs needed by opencv (present in requirements).
# Per project instructions: only add these because opencv is included in the requirements.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       libgl1-mesa-glx libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Upgrade pip
RUN python -m pip install --upgrade pip

# Copy requirements and install Python deps
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Copy application code
COPY . /app

# Ensure uploads directory exists (for resume storage)
RUN mkdir -p /app/static/uploads

EXPOSE 8000

# Start the FastAPI app. In development you may want to add --reload.
CMD ["uvicorn", "main_fastapi:app", "--host", "0.0.0.0", "--port", "8000"]
