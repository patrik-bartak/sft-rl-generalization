#!/usr/bin/bash

printf "%100s" " " | tr ' ' '-'
echo ""
echo "Setting up Scala"
printf "%100s" " " | tr ' ' '-'
echo ""

apt-get install -y scala

echo "Scala installation complete"
scala -version 