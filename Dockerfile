FROM python:3.12-slim@sha256:12316debbfb86890f6b2d825820612741ba527ad5a44e3902759141d572bfe8f

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
ENV GIT_PYTHON_REFRESH=quiet
COPY app app
COPY nimbus nimbus
COPY config config
COPY tools tools
COPY tests tests
COPY data data
COPY infra infra
COPY reports/EXPERIMENT.md reports/EVALUATION.md reports/

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
