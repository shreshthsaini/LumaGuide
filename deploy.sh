#!/usr/bin/env bash
#
# Deploy LumaGuide-site to GitHub Pages.
# Run this from inside the LumaGuide-site/ folder on your Mac.
#
# Usage:
#   bash deploy.sh                       # interactive
#   bash deploy.sh --gh                  # use the gh CLI (creates the repo for you)
#
set -euo pipefail

REPO_NAME="LumaGuide"
GH_USER="shreshthsaini"
REMOTE_URL="https://github.com/${GH_USER}/${REPO_NAME}.git"

echo "▸ Cleaning any partial git state…"
rm -rf .git

echo "▸ Initializing fresh repo…"
git init -q -b main

# Use your existing global git identity if set, otherwise fall back to these.
if ! git config user.name  >/dev/null; then git config user.name  "Shreshth Saini"; fi
if ! git config user.email >/dev/null; then git config user.email "saini.2@utexas.edu"; fi

echo "▸ Staging files…"
git add -A
git commit -q -m "Initial commit: LumaGuide project page"

if [[ "${1:-}" == "--gh" ]] && command -v gh >/dev/null 2>&1; then
  echo "▸ Creating repo via gh CLI and pushing…"
  gh repo create "${GH_USER}/${REPO_NAME}" --public --source=. --remote=origin --push
else
  echo
  echo "Repo is ready locally. To push:"
  echo
  echo "  1) Create an empty PUBLIC repo at:  https://github.com/new"
  echo "       owner: ${GH_USER}"
  echo "       name:  ${REPO_NAME}"
  echo "       (do NOT add a README, license, or .gitignore)"
  echo
  echo "  2) Then run:"
  echo "       git remote add origin ${REMOTE_URL}"
  echo "       git push -u origin main"
  echo
fi

echo
echo "▸ After pushing, enable GitHub Pages:"
echo "    Repo Settings → Pages → Source: Deploy from a branch → Branch: main / (root)"
echo
echo "Your site will go live at:  https://${GH_USER}.github.io/${REPO_NAME}/"
