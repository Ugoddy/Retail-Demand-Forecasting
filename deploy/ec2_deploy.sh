#!/usr/bin/env bash
# Deploy or update the app on an Ubuntu EC2 instance.
# Usage (on the server):  bash deploy/ec2_deploy.sh [HOST_PORT]
# HOST_PORT defaults to 8501 - open the same port in the instance's security group.
set -euo pipefail

HOST_PORT="${1:-8501}"
IMAGE="retail-forecast-app"
REPO_URL="https://github.com/Ugoddy/Retail-Demand-Forecasting.git"
DIR="$HOME/Retail-Demand-Forecasting"

# 1. Install Docker if it is missing
if ! command -v docker >/dev/null 2>&1; then
  sudo apt-get update -y
  sudo apt-get install -y docker.io git
  sudo systemctl enable --now docker
fi

# 2. Get the latest code
if [ -d "$DIR/.git" ]; then
  git -C "$DIR" pull --ff-only
else
  git clone "$REPO_URL" "$DIR"
fi
cd "$DIR"

# 3. Build and (re)start the container; it restarts automatically after a reboot
sudo docker build -t "$IMAGE" .
sudo docker rm -f "$IMAGE" >/dev/null 2>&1 || true
sudo docker run -d --name "$IMAGE" --restart unless-stopped -p "$HOST_PORT:8501" "$IMAGE"

# 4. Confirm it is healthy
for i in $(seq 1 30); do
  if curl -sf "http://localhost:$HOST_PORT/_stcore/health" >/dev/null; then
    echo "App is running on port $HOST_PORT"
    exit 0
  fi
  sleep 2
done
echo "App did not become healthy - recent logs:"; sudo docker logs --tail 50 "$IMAGE"; exit 1
