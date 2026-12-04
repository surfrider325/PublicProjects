#!/usr/bin/env bash
# Install or update the market-data stack on the EC2 server.
# Run on the server from the folder holding these files:   bash deploy.sh
# First run creates /opt/market-data/.env, reusing the Massive key that the
# vol-scanner bootstrap already stored in /opt/vol-scanner/.env, and a random
# database password. Secrets never leave the server.
set -euo pipefail

APP_DIR=/opt/market-data
SRC_DIR="$(cd "$(dirname "$0")" && pwd)"

sudo mkdir -p "$APP_DIR"
sudo chown "$USER":"$USER" "$APP_DIR"

if [[ "$SRC_DIR" != "$APP_DIR" ]]; then
  rsync -a --delete --exclude .env "$SRC_DIR"/ "$APP_DIR"/
fi
cd "$APP_DIR"

if [[ ! -f .env ]]; then
  KEY=""
  if [[ -r /opt/vol-scanner/.env ]]; then
    KEY="$(grep -E '^MASSIVE_API_KEY=' /opt/vol-scanner/.env | head -1 | cut -d= -f2-)"
  fi
  if [[ -z "$KEY" ]]; then
    read -rsp "Massive API key (input hidden): " KEY; echo
  fi
  umask 077
  cat > .env <<EOF
# market-data secrets. Keep private (chmod 600).
MASSIVE_API_KEY=${KEY}
POSTGRES_PASSWORD=$(openssl rand -hex 24)
EOF
  echo "wrote $APP_DIR/.env"
fi

docker compose up -d --build --remove-orphans
docker compose ps
echo
echo "Logs:      cd $APP_DIR && docker compose logs -f collector"
echo "Status:    cd $APP_DIR && docker compose exec collector python collector.py status"
echo "Backfill:  cd $APP_DIR && docker compose run -d --rm --name md-backfill collector python collector.py backfill --years 2"
