# Copyright (c) 2026 Christian Hayes <ceh303@gmail.com>
"""
UBX Binary Protocol Parser for u-blox M9N GPS Receiver
Parses GNSS positioning and velocity solutions from u-blox binary format
Reference: u-blox M9 Interface Description (UBX Protocol)
"""

import struct
import numpy as np
from dataclasses import dataclass
from enum import IntEnum
from typing import Optional, Tuple

# ═════════════════════════════════════════════════════════════════════════════
# UBX Message Classes & IDs
# ═════════════════════════════════════════════════════════════════════════════

class UBXClass(IntEnum):
    """UBX Message Classes"""
    NAV = 0x01      # Navigation
    RXM = 0x02      # Receiver Manager
    INF = 0x04      # Information
    ACK = 0x05      # Acknowledgement
    CFG = 0x06      # Configuration
    UPD = 0x09      # Firmware Update
    MON = 0x0A      # Monitoring
    AID = 0x0B      # AssistNow Autonomous
    TIM = 0x0D      # Timing
    ESF = 0x10      # External Sensor Fusion
    MGA = 0x13      # Multiple GNSS Assistance
    LOG = 0x21      # Logging
    SEC = 0x27      # Security

class UBXId(IntEnum):
    """UBX Navigation Message IDs"""
    NAV_PVT = 0x07   # Position, Velocity, Time
    NAV_VELNED = 0x12  # Velocity in NED frame

# ═════════════════════════════════════════════════════════════════════════════
# Data Structures
# ═════════════════════════════════════════════════════════════════════════════

@dataclass
class UBXNavPVT:
    """UBX Navigation Position Velocity Time (NAV-PVT)
    Message Length: 92 bytes (excluding header/checksum)
    """
    iTOW: int           # GPS time of week (ms)
    year: int           # UTC year (1999–2099)
    month: int          # UTC month (1–12)
    day: int            # UTC day of month
    hour: int           # UTC hour (0–23)
    min: int            # UTC minute (0–59)
    sec: int            # UTC second (0–59)
    valid: int          # Validity flags
    tAcc: int           # Time accuracy estimate (ns)
    nano: int           # Nanosecond part of second (±500,000,000 ns)
    fixType: int        # GNSS fix type (0=no, 2=2D, 3=3D, 4=GNSS+dead-reck)
    flags: int          # Status flags
    numSV: int          # Number of satellites used
    lon: float          # Longitude (degrees, ×10^-7)
    lat: float          # Latitude (degrees, ×10^-7)
    height: float       # Height above ellipsoid (mm)
    hMSL: float         # Height above mean sea level (mm)
    hAcc: float         # Horizontal accuracy estimate (mm)
    vAcc: float         # Vertical accuracy estimate (mm)
    velN: float         # Velocity North (mm/s)
    velE: float         # Velocity East (mm/s)
    velD: float         # Velocity Down (mm/s)
    gSpeed: float       # Ground speed (mm/s)
    heading: float      # Heading of motion (degrees, ×10^-5)
    sAcc: float         # Speed accuracy estimate (mm/s)
    headingAcc: float   # Heading accuracy estimate (degrees, ×10^-5)
    pDOP: float         # Position dilution of precision (×100)
    flags2: int         # Additional status flags
    reserved: int       # Reserved

    def to_ned(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Convert to NED position (meters) and velocity (m/s)"""
        # Simple approximation: 1 degree ≈ 111,319.5 meters at equator
        # For better accuracy, use geodetic library
        lat_m = (self.lat * 1e-7) * 111319.5
        lon_m = (self.lon * 1e-7) * 111319.5 * np.cos(np.deg2rad(self.lat * 1e-7))
        alt_m = self.height / 1000.0
        
        # NED: North-East-Down (down is positive)
        pos_ned = np.array([lat_m, lon_m, -alt_m])
        vel_ned = np.array([self.velN, self.velE, self.velD]) / 1000.0  # mm/s → m/s
        
        # Accuracy covariance
        h_acc = self.hAcc / 1000.0  # mm → m
        v_acc = self.vAcc / 1000.0
        s_acc = self.sAcc / 1000.0
        
        return pos_ned, vel_ned, np.array([h_acc, h_acc, v_acc])

# ═════════════════════════════════════════════════════════════════════════════
# UBX Frame Parser
# ═════════════════════════════════════════════════════════════════════════════

class UBXParser:
    """Parse UBX binary messages from u-blox GNSS receiver"""
    
    def __init__(self):
        self.buffer = bytearray()
        self.sync_char_1 = 0xB5  # 'µ'
        self.sync_char_2 = 0x62  # 'b'
    
    def add_data(self, data: bytes):
        """Add serial data to parsing buffer"""
        self.buffer.extend(data)
    
    def parse_frame(self) -> Optional[Tuple[int, int, bytes]]:
        """Extract one complete UBX frame from buffer
        Returns: (class, id, payload) or None if no complete frame
        """
        # Find sync characters
        while len(self.buffer) >= 2:
            if self.buffer[0] == self.sync_char_1 and self.buffer[1] == self.sync_char_2:
                break
            self.buffer.pop(0)
        
        if len(self.buffer) < 8:  # Need at least header + length (2) + checksum (2)
            return None
        
        # Parse header
        msg_class = self.buffer[2]
        msg_id = self.buffer[3]
        length = struct.unpack('<H', self.buffer[4:6])[0]
        
        # Check if we have complete frame
        frame_len = 8 + length  # header(2) + class(1) + id(1) + len(2) + payload(len) + checksum(2)
        if len(self.buffer) < frame_len:
            return None
        
        # Extract frame
        frame = bytes(self.buffer[:frame_len])
        self.buffer = self.buffer[frame_len:]
        
        # Verify checksum
        if self._verify_checksum(frame):
            payload = frame[6:6+length]
            return msg_class, msg_id, payload
        else:
            return None  # Checksum error; frame discarded
    
    @staticmethod
    def _verify_checksum(frame: bytes) -> bool:
        """Verify UBX frame checksum (Fletcher's 16-bit)"""
        ck_a, ck_b = 0, 0
        for byte in frame[2:-2]:  # Skip sync chars and checksum bytes
            ck_a = (ck_a + byte) & 0xFF
            ck_b = (ck_b + ck_a) & 0xFF
        
        return frame[-2] == ck_a and frame[-1] == ck_b
    
    @staticmethod
    def parse_nav_pvt(payload: bytes) -> Optional[UBXNavPVT]:
        """Parse UBX-NAV-PVT message (92 bytes)"""
        if len(payload) < 92:
            return None

        # Consistent format — 29 values, 79 bytes consumed.
        # H for year (uint16 supports 2026+), i for lon/lat (int32 required for ±180°×1e7).
        _FMT = '<IH5BBIi3B4i2I3iIiIIH2B'
        (iTOW, year, month, day, hour, minute, second, valid,
         tAcc, nano, fixType, flags, numSV, lon, lat, height, hMSL,
         hAcc, vAcc, velN, velE, velD, gSpeed, heading, sAcc,
         headingAcc, pDOP, flags2, reserved) = struct.unpack(_FMT, payload[:struct.calcsize(_FMT)])

        return UBXNavPVT(
            iTOW=iTOW, year=year, month=month, day=day, hour=hour, min=minute, sec=second,
            valid=valid, tAcc=tAcc, nano=nano, fixType=fixType, flags=flags,
            numSV=numSV, lon=lon, lat=lat, height=height, hMSL=hMSL,
            hAcc=hAcc, vAcc=vAcc, velN=velN, velE=velE, velD=velD,
            gSpeed=gSpeed, heading=heading, sAcc=sAcc, headingAcc=headingAcc,
            pDOP=pDOP, flags2=flags2, reserved=reserved
        )

# ═════════════════════════════════════════════════════════════════════════════
# Simulated GPS Data Source (for testing without hardware)
# ═════════════════════════════════════════════════════════════════════════════

def generate_ubx_frame(msg_class: int, msg_id: int, payload: bytes) -> bytes:
    """Construct a complete UBX frame with checksum"""
    length = len(payload)
    frame = struct.pack('<BBBBH', 0xB5, 0x62, msg_class, msg_id, length)
    frame += payload
    
    # Compute checksum
    ck_a, ck_b = 0, 0
    for byte in frame[2:]:
        ck_a = (ck_a + byte) & 0xFF
        ck_b = (ck_b + ck_a) & 0xFF
    
    frame += bytes([ck_a, ck_b])
    return frame

def create_ubx_nav_pvt(pos_lla: np.ndarray, vel_ned: np.ndarray, 
                       accuracy: np.ndarray, epoch: int) -> bytes:
    """Create synthetic UBX-NAV-PVT message for testing
    
    Args:
        pos_lla: [lat, lon, alt_m] in degrees and meters
        vel_ned: [vN, vE, vD] in m/s
        accuracy: [h_acc, v_acc] in meters
        epoch: GPS week epoch number
    """
    lat_raw = int(pos_lla[0] * 1e7)
    lon_raw = int(pos_lla[1] * 1e7)
    height_mm = int(pos_lla[2] * 1000)
    
    velN_mms = int(vel_ned[0] * 1000)
    velE_mms = int(vel_ned[1] * 1000)
    velD_mms = int(vel_ned[2] * 1000)
    
    h_acc_mm = int(accuracy[0] * 1000)
    v_acc_mm = int(accuracy[1] * 1000)
    
    # Pack using the same format as parse_nav_pvt to guarantee roundtrip consistency.
    # <IH5BBIi3B4i2I3iIiIIH2B = 79 bytes covering all 29 UBXNavPVT fields.
    _FMT = '<IH5BBIi3B4i2I3iIiIIH2B'
    gspeed_mms = int(np.sqrt(max(0.0, vel_ned[0]**2 + vel_ned[1]**2)) * 1000)
    payload = struct.pack(_FMT,
        epoch * 1000,               # iTOW  (I)
        2026,                        # year  (H — uint16 fits 2026 correctly)
        4, 19, 12, 0, 0,            # month, day, hour, min, sec  (5B)
        0x03,                        # valid  (B)
        100,                         # tAcc  (I)
        0,                           # nano  (i)
        3, 0x00, 12,                 # fixType=3D, flags, numSV  (3B)
        lon_raw, lat_raw,            # lon, lat  (2×i, int32 supports ±180°×1e7)
        height_mm, height_mm,        # height, hMSL  (2×i)
        h_acc_mm, v_acc_mm,          # hAcc, vAcc  (2×I)
        velN_mms, velE_mms, velD_mms, # velN, velE, velD  (3×i)
        gspeed_mms,                  # gSpeed  (I)
        0,                           # heading  (i)
        50,                          # sAcc  (I)
        36000,                       # headingAcc  (I)
        100,                         # pDOP  (H)
        0, 0,                        # flags2, reserved  (2B)
    )
    # Pad to required 92-byte minimum (hardware NAV-PVT is always exactly 92 bytes)
    payload = payload.ljust(92, b'\x00')
    
    return generate_ubx_frame(UBXClass.NAV, UBXId.NAV_PVT, payload)

# Example usage
if __name__ == "__main__":
    # Test: Create and parse a synthetic UBX frame
    pos_lla = np.array([51.5074, -0.1278, 50.0])  # London, 50m altitude
    vel_ned = np.array([10.0, 0.0, 0.0])
    accuracy = np.array([2.5, 5.0])
    
    frame = create_ubx_nav_pvt(pos_lla, vel_ned, accuracy, epoch=0)
    print(f"Generated UBX frame: {len(frame)} bytes")
    print(f"Hex: {frame.hex()}")
    
    # Parse it back
    parser = UBXParser()
    parser.add_data(frame)
    result = parser.parse_frame()
    if result:
        msg_class, msg_id, payload = result
        pvt = UBXParser.parse_nav_pvt(payload)
        if pvt:
            pos, vel, acc = pvt.to_ned()
            print(f"Parsed position (NED): {pos}")
            print(f"Parsed velocity: {vel}")
            print(f"Parsed accuracy: {acc}")
