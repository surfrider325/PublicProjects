#!/usr/bin/env bash
# One-time setup of a fresh Lightsail (Ubuntu 24.04) instance for the Volatility Expansion Scanner.
# Run as the default 'ubuntu' user:
#     curl -fsSL https://raw.githubusercontent.com/surfrider325/PublicProjects/ray/volatility_scanner/deploy/bootstrap.sh -o bootstrap.sh
#     bash bootstrap.sh
# It installs Docker, adds swap, and writes /opt/vol-scanner/{.env,auth.caddy}. Secrets stay on the server.
# After this, every push to the 'ray' branch deploys automatically via GitHub Actions.
set -euo pipefail

APP_DIR=/opt/vol-scanner
DEPLOY_USER="${SUDO_USER:-$USER}"

echo "==> Installing Docker"
if ! command -v docker >/dev/null; then
  curl -fsSL https://get.docker.com | sudo sh
fi
sudo usermod -aG docker "$DEPLOY_USER"
sudo systemctl enable --now docker

echo "==> Adding 2 GB swap (headroom when the scanner scores 500 tickers)"
if ! sudo swapon --show | grep -q /swapfile; then
  sudo fallocate -l 2G /swapfile && sudo chmod 600 /swapfile
  sudo mkswap /swapfile >/dev/null && sudo swapon /swapfile
  echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab >/dev/null
fi

echo "==> Creating $APP_DIR"
sudo mkdir -p "$APP_DIR"
sudo chown "$DEPLOY_USER":"$DEPLOY_USER" "$APP_DIR"
cd "$APP_DIR"

if [[ ! -f .env ]]; then
  read -rsp "Massive API key (input hidden): " MASSIVE_API_KEY; echo
  read -rp  "Site address [':80' = plain HTTP on the IP, or a domain like scanner.example.com]: " SITE_ADDRESS
  SITE_ADDRESS="${SITE_ADDRESS:-:80}"
  umask 077
  cat > .env <<EOF
# app settings (read by every container). Keep this file private: chmod 600.
DATA_SOURCE=massive
MASSIVE_API_KEY=${MASSIVE_API_KEY}
SITE_ADDRESS=${SITE_ADDRESS}
TAG=latest
EOF
  echo "    wrote .env"
fi

if [[ ! -f auth.caddy ]]; then
  read -rp  "Login username for the app: " AUTH_USER
  read -rsp "Login password (input hidden): " AUTH_PW; echo
  HASH=$(sudo docker run --rm caddy:2 caddy hash-password --plaintext "$AUTH_PW")
  umask 077
  printf 'basic_auth {\n\t%s %s\n}\n' "$AUTH_USER" "$HASH" > auth.caddy
  chmod 644 auth.caddy   # caddy container reads it; it holds a bcrypt hash, not the password
  echo "    wrote auth.caddy"
fi

echo
echo "Done. Remaining one-time steps (see volatility_scanner/deploy/README.md):"
echo "  1. Add the GitHub Actions deploy key to ~/.ssh/authorized_keys on this server."
echo "  2. Add repo secrets LIGHTSAIL_HOST and LIGHTSAIL_SSH_KEY in GitHub."
echo "  3. Push to 'ray' (or run the workflow manually) -> the first deploy starts the app."
echo "Log out and back in once so '$DEPLOY_USER' can run docker without sudo."
