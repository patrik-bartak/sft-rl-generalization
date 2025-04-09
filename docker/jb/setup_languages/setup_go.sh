#!/usr/bin/bash

printf "%100s" " " | tr ' ' '-'
echo ""
echo "Setting up Go"
printf "%100s" " " | tr ' ' '-'
echo ""

cd /usr/local
wget https://go.dev/dl/go1.19.1.linux-amd64.tar.gz
tar -xzvf go1.19.1.linux-amd64.tar.gz
rm go1.19.1.linux-amd64.tar.gz
export PATH="$PATH:/usr/local/go/bin"

# Add to bashrc for persistence
echo 'export PATH="$PATH:/usr/local/go/bin"' >> ~/.bashrc

echo "Go installation complete"
go version 