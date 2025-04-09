#!/usr/bin/bash

printf "%100s" " " | tr ' ' '-'
echo ""
echo "Setting up PHP"
printf "%100s" " " | tr ' ' '-'
echo ""

apt install -y software-properties-common ca-certificates lsb-release apt-transport-https
add-apt-repository -y ppa:ondrej/php
apt update
apt install -y php8.0
apt install -y php-{pear,cgi,pdo,common,curl,mbstring,gd,mysqlnd,gettext,bcmath,json,xml,fpm,intl,zip}

echo "PHP installation complete"
php --version 