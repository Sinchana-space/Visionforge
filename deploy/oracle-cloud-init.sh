#!/bin/bash
# Oracle Cloud (Ubuntu 22.04/24.04, Ampere A1 or x86) first-boot script for VisionForge.
# Paste into: Create instance → Show advanced options → Management → Initialization script.
# Progress log on the VM: /var/log/visionforge-setup.log
exec > /var/log/visionforge-setup.log 2>&1
set -eux

# Oracle's Ubuntu images block inbound traffic in iptables; open port 80
iptables -I INPUT 6 -m state --state NEW -p tcp --dport 80 -j ACCEPT
netfilter-persistent save || true

apt-get update
apt-get install -y docker.io git
systemctl enable --now docker

git clone --depth 1 https://github.com/Sinchana-space/Visionforge /opt/visionforge
cd /opt/visionforge
docker build -t visionforge .
docker run -d --name visionforge --restart unless-stopped -p 80:7860 \
  -v vf-data:/app/data -v vf-models:/app/models visionforge

echo "VisionForge is up on port 80"
