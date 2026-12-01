# Deploying to AWS Lightsail (CI/CD from GitHub)

```
push to feature/**  ──► test ──► build image (ghcr.io/surfrider325/vol-scanner:sha-xxxxxxx)
PR into ray         ──► test
merge / push to ray ──► test ──► build (+ :latest) ──► deploy to Lightsail over SSH ──► health check
```

The server runs three containers (`docker-compose.yml`):

| Container | Job |
|---|---|
| `app` | Streamlit on port 8501, reachable only through Caddy |
| `refresher` | Keeps the Massive daily-bar cache current. It makes one API call every 15 minutes; the first fill takes about 45 seconds. |
| `caddy` | Public entry point on ports 80/443. It asks for a password and gets HTTPS certificates automatically once you give it a domain. |

Secrets (the Massive key and the login hash) live only on the server, in `/opt/vol-scanner/.env` and `auth.caddy`. GitHub holds only the SSH deploy key.

## One-time setup (about 15 minutes)

### 1. Create the server
In the Lightsail console, choose **Create instance**:
- **Region:** us-east-1 (Virginia)
- **Image:** Linux/Unix, OS Only, **Ubuntu 24.04 LTS**
- **Plan:** **$24/mo**, 4 GB RAM / 2 vCPU / 80 GB SSD (General purpose, dual-stack)
- **Name:** `vol-scanner`

When it's running:
- **Networking:** attach a **static IP**. Otherwise the address changes on every restart and deploys break.
- **Networking → IPv4 firewall:** keep SSH (22). Add HTTP (80) and HTTPS (443). Restrict 80/443 to your home IP unless you set up a domain (step 4).

### 2. Run the bootstrap
Connect with the browser SSH button, then run:
```bash
curl -fsSL https://raw.githubusercontent.com/surfrider325/PublicProjects/ray/volatility_scanner/deploy/bootstrap.sh -o bootstrap.sh
bash bootstrap.sh
```
It asks for your Massive API key, the site address (`:80` for now), and a username and password for the app. Log out and back in afterwards.

### 3. Create a deploy key and add the GitHub secrets
On your PC (PowerShell):
```powershell
ssh-keygen -t ed25519 -f $HOME\.ssh\vol_scanner_deploy -N '""' -C "github-actions-deploy"
Get-Content $HOME\.ssh\vol_scanner_deploy.pub    # copy this line
```
On the server, paste that line into `~/.ssh/authorized_keys`:
```bash
echo "ssh-ed25519 AAAA... github-actions-deploy" >> ~/.ssh/authorized_keys
```
In GitHub, go to **repo → Settings → Secrets and variables → Actions → New repository secret**:

| Secret | Value |
|---|---|
| `LIGHTSAIL_HOST` | the static IP |
| `LIGHTSAIL_SSH_KEY` | the full contents of `vol_scanner_deploy` (the private key) |
| `LIGHTSAIL_KNOWN_HOSTS` *(optional, recommended)* | the output of `ssh-keyscan -H <static IP>`, which pins the server's identity |

Optionally, add an approval step: create **Settings → Environments → `production`** and add yourself as a required reviewer. Each deploy will then wait for your click.

### 4. HTTPS with your own domain (optional)
1. Point a DNS **A record** (e.g. `scanner.yourdomain.com`) at the static IP.
2. Edit `/opt/vol-scanner/.env` and set `SITE_ADDRESS=scanner.yourdomain.com`.
3. Run `docker compose up -d caddy`.

Caddy gets and renews the certificate automatically. You can then open 80/443 to everyone, because the password prompt still protects the app.

### 5. First deploy
Merge the PR into `ray`, or go to **Actions → vol-scanner → Run workflow** on `ray`. Then open `http://<static IP>` (or your domain) and log in.

## Day to day
- **Change the app:** push to a `feature/*` branch (CI runs the tests and builds the image), open a PR, and merge. It deploys in about 3 minutes.
- **Retrain the model:** run `python vol_model_train.py` locally (it needs your Massive store). Copy `models/vol5_lgbm.txt` and `vol5_meta.json` into this folder, commit, and merge. The deploy ships the new model, and the tests check that it still matches the feature code.
- **Roll back:** re-run an earlier successful workflow run. Or, on the server, set `TAG=sha-<older>` in `.env` and run `docker compose up -d`.
- **Logs:** `cd /opt/vol-scanner && docker compose logs -f app refresher`

## Cost
- **Server:** the Lightsail plan is a flat $24 a month.
- **Image storage:** GHCR stores the images free for public repos.
- **Billing note:** stopping the instance does *not* stop billing. Delete it to stop paying.
