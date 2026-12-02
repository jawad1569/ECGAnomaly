# Shared MLflow tracking server for the team (runs next to the API on the EC2 instance).
# Same MLflow version as requirements-dev.txt, with the basic-auth extra for user logins.
FROM python:3.11-slim

RUN pip install --no-cache-dir "mlflow[auth]==3.18.0" \
    && useradd --create-home --uid 1000 mlflow
USER mlflow
WORKDIR /mlflow
EXPOSE 5000
