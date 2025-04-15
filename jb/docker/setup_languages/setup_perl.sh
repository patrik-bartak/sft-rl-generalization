#!/usr/bin/bash

printf "%100s" " " | tr ' ' '-'
echo ""
echo "Setting up Perl"
printf "%100s" " " | tr ' ' '-'
echo ""

apt-get install -y cpanminus
cpanm Data::Compare

echo "Perl installation complete"
perl --version 