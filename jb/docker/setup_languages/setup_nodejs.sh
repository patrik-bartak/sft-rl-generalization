#!/usr/bin/bash

printf "%100s" " " | tr ' ' '-'
echo ""
echo "Setting up JavaScript/Node.js"
printf "%100s" " " | tr ' ' '-'
echo ""

curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.39.5/install.sh | bash
export NVM_DIR="/root/.nvm"
[ -s "$NVM_DIR/nvm.sh" ] && \. "$NVM_DIR/nvm.sh"
apt install -y npm
$NVM_DIR/nvm.sh install 16.10.0
$NVM_DIR/nvm.sh alias default 16.10.0
export PATH="$NVM_DIR/versions/node/v16.10.0/bin:$PATH"

# Add to bashrc for persistence
echo 'export NVM_DIR="/root/.nvm"' >> ~/.bashrc
echo '[ -s "$NVM_DIR/nvm.sh" ] && \. "$NVM_DIR/nvm.sh"' >> ~/.bashrc
echo 'export PATH="$NVM_DIR/versions/node/v16.10.0/bin:$PATH"' >> ~/.bashrc

echo "Node.js installation complete"
node --version
npm --version 