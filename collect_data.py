import socket
import numpy as np
import os
import time

# Configuration
UDP_PORT = 5500
PACKETS_PER_SAMPLE = 1000  # About 5-10 seconds of data
SOCKET_TIMEOUT = 10.0      # Seconds to wait between packets before giving up

def record_sample(label, sample_num, sock):
    print(f"\n[RECORDING] Category: {label.upper()} | Sample: #{sample_num}")
    print("Action: Perform the movement now...")
    print(f"Listening for packets on UDP port {UDP_PORT}...")
    
    samples = []
    expected_len = None  # Will be set from the first valid packet

    while len(samples) < PACKETS_PER_SAMPLE:
        try:
            data, addr = sock.recvfrom(65535)
            if len(data) > 18:
                # Extract raw CSI payload (skipping 18-byte Nexmon header)
                payload = np.frombuffer(data[18:], dtype=np.int16)

                # Lock in the expected length from the very first packet
                if expected_len is None:
                    expected_len = len(payload)
                    print(f"CSI payload length locked at {expected_len} int16 values per packet.")

                # Normalize: truncate if too long, pad with zeros if too short
                if len(payload) >= expected_len:
                    payload = payload[:expected_len]
                else:
                    payload = np.pad(payload, (0, expected_len - len(payload)))

                samples.append(payload)

                if len(samples) % 100 == 0:
                    print(f"Progress: {len(samples)}/{PACKETS_PER_SAMPLE}")
            else:
                if len(samples) == 0:
                    print(f"Received small packet ({len(data)} bytes) from {addr}. Expected > 18 bytes.")
        except socket.timeout:
            if len(samples) == 0:
                print("Waiting for data... (Make sure your device is sending CSI data to this IP)")
            else:
                print(f"Timeout. Collected {len(samples)}/{PACKETS_PER_SAMPLE} packets. Saving partial data...")
                break
        except Exception as e:
            print(f"Packet error: {e}")
            continue  # Skip bad packet, don't abort the whole sample

    # Ensure folder exists
    os.makedirs(f"data/{label}", exist_ok=True)

    if len(samples) == 0:
        print("No data collected. Skipping save.")
        return

    # Save to file — shape: (num_packets, payload_len)
    filepath = f"data/{label}/sample_{sample_num}.npy"
    arr = np.array(samples)  # Safe: all payloads are now the same length
    np.save(filepath, arr)
    print(f"Saved {arr.shape} array to: {filepath}")

# Main Loop
category = input("Enter category to record (quiet / human / seismic): ").lower().strip()
if category in ['quiet', 'human', 'seismic']:
    # Initialize socket once outside the loop
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    # Allow immediate reuse of the port
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    # Set a timeout so it doesn't hang forever
    sock.settimeout(SOCKET_TIMEOUT)
    # Increase buffer size for high-speed CSI data
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1024 * 1024)
    
    try:
        sock.bind(("0.0.0.0", UDP_PORT))
        for i in range(1, 21):
            input(f"\nPress Enter to record {category} sample #{i}...")
            try:
                record_sample(category, i, sock)
            except Exception as e:
                print(f"Sample #{i} failed: {e}. Skipping to next...")
            time.sleep(1)
    except Exception as e:
        print(f"Error initializing or running collection: {e}")
    finally:
        print("\nClosing socket...")
        sock.close()
else:
    print("Invalid category. Please use quiet, human, or seismic.")