# Copyright (c) 2026 Christian Hayes <ceh303@gmail.com>
"""
MAVLink Protocol Output & CSV Logging for dronewarp Navigation Filter
Enables integration with standard autopilot ecosystem (PX4, ArduPilot, QGroundControl)
Reference: MAVLink https://mavlink.io/
"""

import struct
import numpy as np
import csv
from datetime import datetime
from typing import Optional, List
from pathlib import Path
import socket

# ═════════════════════════════════════════════════════════════════════════════
# MAVLink Message Definitions
# ═════════════════════════════════════════════════════════════════════════════

class MAVLinkMessageId:
    """MAVLink Message IDs used for navigation output"""
    GLOBAL_POSITION_INT = 33        # GPS + altitude + heading
    LOCAL_POSITION_NED = 32         # Local position in NED frame
    ATTITUDE = 30                   # Attitude quaternion
    ESTIMATOR_STATUS = 230          # Extended system state

class MAVLinkSystemId:
    """MAVLink System IDs"""
    AUTOPILOT = 1
    ONBOARD_COMPUTER = 192

class MAVLinkComponentId:
    """MAVLink Component IDs"""
    AUTOPILOT = 1
    ONBOARD_COMPUTER = 199

# ═════════════════════════════════════════════════════════════════════════════
# MAVLink Frame Constructor
# ═════════════════════════════════════════════════════════════════════════════

class MAVLinkFramer:
    """Construct and transmit MAVLink protocol messages
    
    MAVLink v1.0 frame format (52 bytes max):
    [STX (1)] [LEN (1)] [SEQ (1)] [SYS_ID (1)] [COMP_ID (1)] [MSG_ID (1)]
    [PAYLOAD (0-48)] [CRC (2)]
    Total: 54 bytes max
    """
    
    STX = 0xFE  # Start-of-text for MAVLink v1.0
    CRC_INIT = 0xFFFF
    
    def __init__(self, system_id: int = 1, component_id: int = 1):
        """
        Initialize MAVLink framer
        
        Args:
            system_id: MAVLink system ID (e.g., 1 for autopilot)
            component_id: MAVLink component ID (e.g., 1 for autopilot)
        """
        self.system_id = system_id
        self.component_id = component_id
        self.sequence = 0
    
    def _compute_crc(self, data: bytes) -> int:
        """Compute CRC16-CCITT for MAVLink payload"""
        crc = self.CRC_INIT
        for byte in data:
            crc = (crc >> 8) | (crc << 8)
            crc ^= byte
            crc ^= (crc & 0xFF) >> 4
            crc ^= (crc << 8) << 4
            crc ^= ((crc & 0xFF) << 4) << 1
            crc &= 0xFFFF
        
        return crc
    
    def create_global_position_int(self, 
                                   lat: float, lon: float, alt_m: float,
                                   vx_ms: float, vy_ms: float, vz_ms: float,
                                   hdg_deg: float = 0.0) -> bytes:
        """
        Create MAVLink GLOBAL_POSITION_INT message (msg_id=33)
        
        Standard message for absolute position in WGS84 coordinates
        Used by QGroundControl, APM, PX4 for map display
        
        Args:
            lat: Latitude (degrees), ×10^7
            lon: Longitude (degrees), ×10^7
            alt_m: Altitude above sea level (meters)
            vx_ms: Velocity X (m/s)
            vy_ms: Velocity Y (m/s)
            vz_ms: Velocity Z (m/s)
            hdg_deg: Heading (degrees), 0–359.99
        """
        msg_id = MAVLinkMessageId.GLOBAL_POSITION_INT
        
        # Convert to wire format
        lat_int = int(lat * 1e7)
        lon_int = int(lon * 1e7)
        alt_mm = int(alt_m * 1000)
        vx = int(vx_ms * 100)
        vy = int(vy_ms * 100)
        vz = int(vz_ms * 100)
        hdg = int(hdg_deg * 100)  # Centidegrees
        
        # Payload: time_boot_ms(4) + lat(4) + lon(4) + alt(4) + relative_alt(4) + 
        #          vx(2) + vy(2) + vz(2) + hdg(2) = 28 bytes
        payload = struct.pack('<I2i2i3hH',
                             0,  # time_boot_ms (0 for now)
                             lat_int, lon_int, alt_mm, int(alt_m * 1000),
                             vx, vy, vz, hdg)
        
        return self._create_frame(msg_id, payload)
    
    def create_local_position_ned(self,
                                  x_m: float, y_m: float, z_m: float,
                                  vx_ms: float, vy_ms: float, vz_ms: float) -> bytes:
        """
        Create MAVLink LOCAL_POSITION_NED message (msg_id=32)
        
        Local position in NED frame (useful for control)
        
        Args:
            x_m: X position (North, meters)
            y_m: Y position (East, meters)
            z_m: Z position (Down, meters)
            vx_ms, vy_ms, vz_ms: Velocity components (m/s)
        """
        msg_id = MAVLinkMessageId.LOCAL_POSITION_NED
        
        payload = struct.pack('<I6f',
                             0,  # time_boot_ms
                             x_m, y_m, z_m, vx_ms, vy_ms, vz_ms)
        
        return self._create_frame(msg_id, payload)
    
    def create_attitude(self,
                       roll_rad: float, pitch_rad: float, yaw_rad: float,
                       rollrate_rs: float, pitchrate_rs: float, yawrate_rs: float) -> bytes:
        """
        Create MAVLink ATTITUDE message (msg_id=30)
        
        Roll/pitch/yaw and body-frame angular rates
        
        Args:
            roll_rad: Roll angle (radians)
            pitch_rad: Pitch angle (radians)
            yaw_rad: Yaw angle (radians)
            rollrate_rs: Roll rate (rad/s)
            pitchrate_rs: Pitch rate (rad/s)
            yawrate_rs: Yaw rate (rad/s)
        """
        msg_id = MAVLinkMessageId.ATTITUDE
        
        payload = struct.pack('<I6f',
                             0,  # time_boot_ms
                             roll_rad, pitch_rad, yaw_rad,
                             rollrate_rs, pitchrate_rs, yawrate_rs)
        
        return self._create_frame(msg_id, payload)
    
    def _create_frame(self, msg_id: int, payload: bytes) -> bytes:
        """
        Construct complete MAVLink v1.0 frame
        
        Frame: [STX] [LEN] [SEQ] [SYS_ID] [COMP_ID] [MSG_ID] [PAYLOAD] [CRC_LO] [CRC_HI]
        """
        header = struct.pack('<BBBBB',
                            self.STX,
                            len(payload),
                            self.sequence % 256,
                            self.system_id,
                            self.component_id)
        
        msg_id_byte = struct.pack('<B', msg_id)
        
        # CRC over LEN, SEQ, SYS_ID, COMP_ID, MSG_ID, PAYLOAD (MAVLink v1 spec)
        crc_data = header[1:] + msg_id_byte + payload
        crc = self._compute_crc(crc_data)
        
        # CRC in little-endian
        checksum = struct.pack('<H', crc)
        
        # Increment sequence
        self.sequence += 1
        
        return header + msg_id_byte + payload + checksum

# ═════════════════════════════════════════════════════════════════════════════
# Output Transports
# ═════════════════════════════════════════════════════════════════════════════

class MAVLinkUDPTransport:
    """Send MAVLink messages via UDP (GCS ground station)"""
    
    def __init__(self, host: str = "127.0.0.1", port: int = 14550):
        """
        Initialize UDP transport
        
        Args:
            host: Target IP address (default: localhost)
            port: Target UDP port (default: QGroundControl standard)
        """
        self.host = host
        self.port = port
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    
    def send(self, frame: bytes) -> int:
        """Send MAVLink frame"""
        return self.sock.sendto(frame, (self.host, self.port))
    
    def close(self):
        """Close UDP socket"""
        self.sock.close()

class MAVLinkSerialTransport:
    """Send MAVLink messages via serial (UART to autopilot)"""
    
    def __init__(self, port: str = "/dev/ttyUSB0", baudrate: int = 115200):
        """
        Initialize serial transport
        
        Args:
            port: Serial port device
            baudrate: Baud rate (default: standard autopilot)
        """
        try:
            import serial
            self.serial = serial.Serial(port, baudrate, timeout=1.0)
        except ImportError:
            print("pyserial not available; serial output disabled")
            self.serial = None
    
    def send(self, frame: bytes) -> int:
        """Send MAVLink frame"""
        if self.serial and self.serial.is_open:
            return self.serial.write(frame)
        return 0
    
    def close(self):
        """Close serial port"""
        if self.serial and self.serial.is_open:
            self.serial.close()

# ═════════════════════════════════════════════════════════════════════════════
# CSV Logging
# ═════════════════════════════════════════════════════════════════════════════

class NavigationLogger:
    """Log navigation filter state to CSV for analysis and debugging"""
    
    def __init__(self, output_file: str = "navigation_log.csv"):
        """
        Initialize CSV logger
        
        Args:
            output_file: Path to output CSV file
        """
        self.output_file = Path(output_file)
        self.file_handle = None
        self.writer = None
        self.header_written = False
    
    def open(self):
        """Open CSV file for writing"""
        self.file_handle = open(self.output_file, 'w', newline='')
        self.writer = csv.writer(self.file_handle)
    
    def close(self):
        """Close CSV file"""
        if self.file_handle:
            self.file_handle.close()
    
    def log_filter_state(self, epoch: int, 
                        pos_ned: np.ndarray, vel_ned: np.ndarray,
                        attitude: np.ndarray, covariance: np.ndarray,
                        gps_innovation: Optional[np.ndarray] = None):
        """
        Log complete filter state to CSV
        
        Columns:
        - epoch, pos_N, pos_E, pos_D, vel_N, vel_E, vel_D
        - roll, pitch, yaw
        - P00, P11, P22,... (covariance diagonal)
        - innovation_N, innovation_E, innovation_D (if available)
        """
        if not self.header_written:
            header = ['epoch',
                     'pos_N', 'pos_E', 'pos_D',
                     'vel_N', 'vel_E', 'vel_D',
                     'roll', 'pitch', 'yaw']
            
            # Covariance matrix diagonal
            for i in range(15):
                header.append(f'P{i}{i}')
            
            # Innovation
            if gps_innovation is not None:
                for i in range(len(gps_innovation)):
                    header.append(f'innov_{i}')
            
            self.writer.writerow(header)
            self.header_written = True
        
        row = [epoch,
               pos_ned[0], pos_ned[1], pos_ned[2],
               vel_ned[0], vel_ned[1], vel_ned[2],
               attitude[0], attitude[1], attitude[2]]
        
        # Add covariance diagonal
        for i in range(15):
            row.append(covariance[i, i])
        
        # Add innovation
        if gps_innovation is not None:
            for val in gps_innovation:
                row.append(val)
        
        self.writer.writerow(row)
        self.file_handle.flush()

# ═════════════════════════════════════════════════════════════════════════════
# Example Usage
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("MAVLink & CSV Logging Test")
    print("=" * 50)
    
    # Test MAVLink frame generation
    framer = MAVLinkFramer(system_id=1, component_id=1)
    
    # Create a global position message
    frame = framer.create_global_position_int(
        lat=51.5074, lon=-0.1278, alt_m=50.0,
        vx_ms=10.0, vy_ms=0.0, vz_ms=0.0,
        hdg_deg=45.0
    )
    
    print(f"Generated MAVLink frame: {len(frame)} bytes")
    print(f"Hex: {frame.hex()}")
    
    # Test CSV logging
    logger = NavigationLogger("test_navigation.csv")
    logger.open()
    
    pos = np.array([100.0, 200.0, -50.0])
    vel = np.array([10.0, 5.0, -0.5])
    attitude = np.array([0.1, 0.05, 0.2])
    cov = np.eye(15) * 0.5
    innov = np.array([0.01, 0.02, 0.03, 0.005, 0.006, 0.007])
    
    logger.log_filter_state(epoch=0, pos_ned=pos, vel_ned=vel, 
                           attitude=attitude, covariance=cov,
                           gps_innovation=innov)
    
    logger.close()
    
    print(f"\nLogged to: {logger.output_file}")
    print("✓ MAVLink & logging test complete")
