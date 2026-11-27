FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
COPY knowledge ./knowledge
COPY evals ./evals
RUN pip install --no-cache-dir . && useradd -m app && chown -R app /app
USER app
EXPOSE 8000
CMD ["uvicorn", "helpdesk_agent.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
