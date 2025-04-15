#!/usr/bin/bash

printf "%100s" " " | tr ' ' '-'
echo ""
echo "Setting up TypeScript"
printf "%100s" " " | tr ' ' '-'
echo ""

# Source NVM to ensure npm is available
export NVM_DIR="/root/.nvm"
[ -s "$NVM_DIR/nvm.sh" ] && \. "$NVM_DIR/nvm.sh"

npm install -g typescript

echo "TypeScript installation complete"
tsc --version 