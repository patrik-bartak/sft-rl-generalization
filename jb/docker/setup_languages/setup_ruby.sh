#!/usr/bin/bash

printf "%100s" " " | tr ' ' '-'
echo ""
echo "Setting up Ruby"
printf "%100s" " " | tr ' ' '-'
echo ""

apt update
apt install -y git curl libssl-dev libreadline-dev zlib1g-dev autoconf bison build-essential libyaml-dev libreadline-dev libncurses5-dev libffi-dev libgdbm-dev
curl -fsSL https://github.com/rbenv/rbenv-installer/raw/HEAD/bin/rbenv-installer | bash
echo 'export PATH="/root/.rbenv/bin:$PATH"' >> ~/.bashrc
echo 'eval "$(rbenv init -)"' >> ~/.bashrc

# Use the full path to rbenv
export PATH="/root/.rbenv/bin:$PATH"
eval "$(/root/.rbenv/bin/rbenv init -)"
/root/.rbenv/bin/rbenv install 3.0.0
/root/.rbenv/bin/rbenv global 3.0.0

echo "Ruby installation complete"
ruby --version 