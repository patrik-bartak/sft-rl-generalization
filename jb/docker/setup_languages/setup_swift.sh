#!/usr/bin/bash

printf "%100s" " " | tr ' ' '-'
echo ""
echo "Setting up Swift"
printf "%100s" " " | tr ' ' '-'
echo ""

cd /usr/local
swift_release="swift-5.7-RELEASE-ubuntu20.04.tar.gz"
wget "https://download.swift.org/swift-5.7-release/ubuntu2004/swift-5.7-RELEASE/$swift_release"
tar -xzvf $swift_release
rm $swift_release
export PATH="$PATH:/usr/local/swift-5.7-RELEASE-ubuntu20.04/usr/bin"

# Add to bashrc for persistence
echo 'export PATH="$PATH:/usr/local/swift-5.7-RELEASE-ubuntu20.04/usr/bin"' >> ~/.bashrc

echo "Swift installation complete"
swift --version 