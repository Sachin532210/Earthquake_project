#!/usr/bin/env python3
"""
Run this on the Raspberry Pi.

Nexmon CSI broadcasts raw packets to 255.255.255.255:5500 on wlan0.
This script receives those broadcasts and forwards each packet
individually (preserving packet boundaries) to the Windows PC via
the direct USB/Ethernet link.

Usage on Pi:
    sudo python3 relay_csi.py

Expected output:
    [relay] Listening for CSI broadcasts on :5500
    [relay] Forwarding to 169.254.90.38:5500
    [relay] Forwarded 100 packets  (last from 10.10.10.10)
    [relay] Forwarded 200 packets  ...
"""

import socket

RECV_PORT = 5500              # Nexmon broadcasts CSI to this port
DEST_IP   = '169.254.90.38'  # Windows PC IP (via USB/Ethernet link) ← change if different
DEST_PORT = 5500              # Port collect_data.py listens on

# --- Receive socket (listens for broadcast UDP on wlan0) ---
recv_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
recv_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
recv_sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)   # Allow receiving broadcasts
recv_sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)  # 4MB buffer
recv_sock.bind(('', RECV_PORT))  # '' binds to all interfaces including wlan0

# --- Send socket (unicasts to Windows PC) ---
send_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

print(f"[relay] Listening for CSI broadcasts on :{RECV_PORT}")
print(f"[relay] Forwarding each packet → {DEST_IP}:{DEST_PORT}")
print(f"[relay] Expected ~128 int16 values per packet (274-byte UDP payload)")
print("[relay] Press Ctrl+C to stop.\n")

count = 0
try:
    while True:
        data, addr = recv_sock.recvfrom(65535)   # One raw CSI packet (274 bytes)
        send_sock.sendto(data, (DEST_IP, DEST_PORT))  # Forward as-is to Windows
        count += 1
        if count % 100 == 0:
            print(f"[relay] Forwarded {count} packets  (last from {addr[0]})")
except KeyboardInterrupt:
    print(f"\n[relay] Stopped. Total packets forwarded: {count}")
finally:
    recv_sock.close()
    send_sock.close()
