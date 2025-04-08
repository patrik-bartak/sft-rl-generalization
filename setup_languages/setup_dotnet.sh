#!/usr/bin/bash

printf "%100s" " " | tr ' ' '-'
echo ""
echo "Setting up .NET/C#"
printf "%100s" " " | tr ' ' '-'
echo ""

apt-get update
apt-get install -y dotnet-sdk-8.0 || apt-get install -y dotnet-sdk-7.0 || apt-get install -y dotnet-sdk-6.0 || echo "Failed to install .NET SDK"

echo ".NET installation complete"
dotnet --version || echo ".NET not installed" 