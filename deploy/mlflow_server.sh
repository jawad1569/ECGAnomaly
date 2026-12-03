#!/usr/bin/env bash
# Shared MLflow tracking server on the EC2 instance, in Docker, next to the ECG API.
#
#   bash ~/mlflow_server.sh            # build (first time) and (re)start the server
#   bash ~/mlflow_server.sh adduser <name>   # create a team login, prints its password once
#
# Data lives in /srv/mlflow on the host:
#   mlflow.db       runs, metrics, model registry (SQLite)
#   artifacts/      run and model artifacts (served through the server: --serve-artifacts)
#   basic_auth.ini  login settings; the admin password is in admin_password (mode 600)
#   server.env      Flask secret key MLflow needs for login sessions (mode 600)
#   basic_auth.db   users and permissions
# Port 5000 must also be opened in the security group for the team's IPs only
# (deploy/mlflow_allow_ip.ps1). There is no HTTPS, so keep the allowlist tight.
set -euo pipefail

DATA=/srv/mlflow
IMAGE=ecg-mlflow:3.18.0
NAME=mlflow
PUBLIC_HOST="${PUBLIC_HOST:-$(curl -s --max-time 5 https://checkip.amazonaws.com || true)}"
HERE="$(cd "$(dirname "$0")" && pwd)"

admin_pw() { sudo cat "$DATA/admin_password"; }

if [ "${1:-}" = "adduser" ]; then
  user="${2:?usage: mlflow_server.sh adduser <name>}"
  pw="$(openssl rand -base64 18 | tr -d '/+=' | cut -c1-20)"
  code=$(curl -s -o /tmp/mlflow_adduser.out -w '%{http_code}' -u "admin:$(admin_pw)" \
    -X POST "http://127.0.0.1:5000/api/2.0/mlflow/users/create" \
    -H 'Content-Type: application/json' -d "{\"username\": \"$user\", \"password\": \"$pw\"}")
  if [ "$code" != "200" ]; then echo "failed ($code): $(cat /tmp/mlflow_adduser.out)"; exit 1; fi
  echo "created user $user"
  echo "password: $pw"
  exit 0
fi

echo "==> Data folder $DATA"
sudo mkdir -p "$DATA/artifacts"
if [ ! -f "$DATA/admin_password" ]; then
  openssl rand -base64 24 | tr -d '/+=' | cut -c1-24 | sudo tee "$DATA/admin_password" >/dev/null
fi
# MLflow's login app needs a fixed Flask secret key (CSRF); keep it across restarts.
if [ ! -f "$DATA/server.env" ]; then
  echo "MLFLOW_FLASK_SERVER_SECRET_KEY=$(openssl rand -hex 32)" | sudo tee "$DATA/server.env" >/dev/null
fi
if [ ! -f "$DATA/basic_auth.ini" ]; then
  sudo tee "$DATA/basic_auth.ini" >/dev/null <<EOF
[mlflow]
default_permission = EDIT
database_uri = sqlite:////mlflow/basic_auth.db
admin_username = admin
admin_password = $(admin_pw)
authorization_function = mlflow.server.auth:authenticate_request_basic_auth
EOF
fi
sudo chown -R 1000:1000 "$DATA"
sudo chmod 600 "$DATA/admin_password" "$DATA/basic_auth.ini" "$DATA/server.env"

echo "==> Image $IMAGE"
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  docker build -t "$IMAGE" "$HERE/mlflow"
fi

echo "==> Container $NAME"
docker rm -f "$NAME" >/dev/null 2>&1 || true
# The instance has 1 GB of RAM shared with the API: MLflow's job runner (GenAI
# evaluation, which we don't use) is switched off, and a hard memory cap means
# MLflow is killed before it can starve the API.
docker run -d --name "$NAME" --restart "${RESTART:-unless-stopped}" \
  -p 5000:5000 -v "$DATA:/mlflow" \
  -e MLFLOW_AUTH_CONFIG_PATH=/mlflow/basic_auth.ini \
  -e MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false \
  -e MLFLOW_SERVER_JOB_ENABLE_PERIODIC_TASKS=false \
  --env-file <(sudo cat "$DATA/server.env") \
  --memory 400m --memory-swap 600m \
  "$IMAGE" \
  mlflow server --host 0.0.0.0 --port 5000 --workers 1 \
    --app-name basic-auth \
    --backend-store-uri sqlite:////mlflow/mlflow.db \
    --serve-artifacts --artifacts-destination /mlflow/artifacts \
    --default-artifact-root mlflow-artifacts:/ \
    --allowed-hosts "localhost,localhost:5000,127.0.0.1,127.0.0.1:5000${PUBLIC_HOST:+,$PUBLIC_HOST,$PUBLIC_HOST:5000}" \
    --cors-allowed-origins "http://localhost:5000,http://127.0.0.1:5000${PUBLIC_HOST:+,http://$PUBLIC_HOST:5000}"
# The web UI's own POSTs carry Origin http://<public ip>:5000; without it in
# --cors-allowed-origins they are refused ("Cross-origin request blocked").

echo "==> Waiting for the server"
for i in $(seq 1 60); do
  code=$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:5000/health || true)
  [ "$code" = "200" ] && { echo "MLflow is up on port 5000"; docker ps --filter "name=$NAME"; exit 0; }
  sleep 2
done
docker logs --tail 40 "$NAME"
exit 1
