# Use official Python base image
FROM python:3.13-slim

# Install system dependencies (curl for healthchecks/installing uv)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install uv using official installer
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Set working directory
WORKDIR /app

# Copy project files
COPY pyproject.toml uv.lock ./
COPY scripts/ ./scripts/

# Install python dependencies using uv
RUN uv sync --frozen --no-dev

# Copy config
COPY config/ ./config/

# Ensure entrypoint is executable
RUN chmod +x scripts/docker-entrypoint.sh

# Set path to use virtualenv
ENV PATH="/app/.venv/bin:$PATH"

# Default command runs the entrypoint
ENTRYPOINT ["/app/scripts/docker-entrypoint.sh"]
