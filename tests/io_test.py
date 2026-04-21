# Copyright (c) 2026 Christian Hayes <ceh303@gmail.com>
"""
dronewarp I/O Test Suite
Comprehensive tests for all hardware interface modules:
  - UBX GPS parser  (ubx_parser.py)
  - MPU-6000 IMU    (mpu6000_driver.py)
  - MAVLink / CSV   (mavlink_output.py)
  - YAML config     (config_loader.py)
  - End-to-end pipeline integration
"""

import struct
import csv
import sys
import os
import tempfile
import time
import socket
import threading
import numpy as np
from pathlib import Path

# ── ensure local modules are on path ──────────────────────────────────────────
_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT / 'core'))
sys.path.insert(0, str(_ROOT / 'hardware'))

from ubx_parser import (
    UBXParser, UBXClass, UBXId,
    generate_ubx_frame, create_ubx_nav_pvt, UBXNavPVT,
)
from mpu6000_driver import (
    MPU6000Driver, IMUMeasurement, MPU6000Register,
    create_imu_driver, calibrate_mpu6000,
)
from mavlink_output import (
    MAVLinkFramer, MAVLinkMessageId, MAVLinkUDPTransport,
    NavigationLogger,
)
from config_loader import (
    ConfigManager, DEFAULT_CONFIG, validate_config,
    create_default_config_file,
)
from run_drone_simulation import NavigationFilter, N_NAV_STATES, GRAVITY

# ── Test result tracking ───────────────────────────────────────────────────────

passed = []
failed = []


def run(name: str, fn):
    """Run one test, record pass/fail with a human-readable name."""
    try:
        fn()
        passed.append(name)
        print(f"  ✅ PASS  {name}")
    except AssertionError as e:
        failed.append((name, str(e)))
        print(f"  ❌ FAIL  {name}: {e}")
    except Exception as e:
        failed.append((name, f"{type(e).__name__}: {e}"))
        print(f"  💥 ERROR {name}: {type(e).__name__}: {e}")


def approx(a, b, tol=1e-4):
    return abs(a - b) <= tol


def approx_array(a, b, tol=1e-4):
    return np.allclose(a, b, atol=tol)


# ══════════════════════════════════════════════════════════════════════════════
# 1.  UBX PARSER
# ══════════════════════════════════════════════════════════════════════════════

print("\n╔═══════════════════════════════╗")
print("║  1.  UBX PARSER               ║")
print("╚═══════════════════════════════╝\n")


def test_ubx_generate_parse_roundtrip():
    """Build a NAV-PVT frame then parse it back; all fields survive."""
    pos_lla = np.array([51.5074, -0.1278, 100.0])
    vel_ned = np.array([10.0, 3.0, -0.5])
    acc     = np.array([2.5, 5.0])

    raw = create_ubx_nav_pvt(pos_lla, vel_ned, acc, epoch=7)

    parser = UBXParser()
    parser.add_data(raw)
    result = parser.parse_frame()
    assert result is not None, "Parser returned None"
    msg_class, msg_id, payload = result
    assert msg_class == UBXClass.NAV,    f"class mismatch: {hex(msg_class)}"
    assert msg_id   == UBXId.NAV_PVT,   f"id mismatch: {hex(msg_id)}"

    pvt = UBXParser.parse_nav_pvt(payload)
    assert pvt is not None, "parse_nav_pvt returned None"
    # Lat/lon round-trips to within 0.1 m (1e-6 degrees × 111 km/deg)
    assert abs(pvt.lat * 1e-7 - pos_lla[0]) < 1e-5, f"lat mismatch: {pvt.lat*1e-7}"
    assert abs(pvt.lon * 1e-7 - pos_lla[1]) < 1e-5, f"lon mismatch: {pvt.lon*1e-7}"
    assert pvt.fixType == 3, f"fixType should be 3 (3D fix), got {pvt.fixType}"


def test_ubx_checksum_valid():
    """A correctly constructed frame passes checksum verification."""
    raw = create_ubx_nav_pvt(
        np.array([0.0, 0.0, 50.0]), np.array([0.0, 0.0, 0.0]),
        np.array([2.5, 5.0]), epoch=0
    )
    assert UBXParser._verify_checksum(raw), "Valid frame failed checksum"


def test_ubx_checksum_corrupt_rejected():
    """Flipping a payload byte makes the checksum fail."""
    raw = bytearray(create_ubx_nav_pvt(
        np.array([0.0, 0.0, 50.0]), np.array([0.0, 0.0, 0.0]),
        np.array([2.5, 5.0]), epoch=0
    ))
    raw[10] ^= 0xFF  # corrupt a byte inside the payload
    assert not UBXParser._verify_checksum(bytes(raw)), "Corrupt frame passed checksum"


def test_ubx_partial_frame_waits():
    """Feeding half the frame yields None; adding rest yields the frame."""
    raw = create_ubx_nav_pvt(
        np.array([51.5, -0.1, 50.0]), np.array([5.0, 0.0, 0.0]),
        np.array([2.5, 5.0]), epoch=0
    )
    half = len(raw) // 2
    parser = UBXParser()
    parser.add_data(raw[:half])
    result1 = parser.parse_frame()
    assert result1 is None, "Should wait for complete frame"

    parser.add_data(raw[half:])
    result2 = parser.parse_frame()
    assert result2 is not None, "Should parse complete frame after second chunk"


def test_ubx_junk_before_sync():
    """Garbage bytes before sync chars are discarded gracefully."""
    raw = create_ubx_nav_pvt(
        np.array([10.0, 20.0, 100.0]), np.array([1.0, 0.0, 0.0]),
        np.array([2.5, 5.0]), epoch=0
    )
    junk = bytes([0xAA, 0xBB, 0xCC, 0xDD])
    parser = UBXParser()
    parser.add_data(junk + raw)
    result = parser.parse_frame()
    assert result is not None, "Should parse frame after junk prefix"


def test_ubx_two_consecutive_frames():
    """Two back-to-back frames in the buffer are each parsed correctly."""
    f1 = create_ubx_nav_pvt(
        np.array([10.0, 20.0, 50.0]), np.array([1.0, 0.0, 0.0]),
        np.array([2.5, 5.0]), epoch=1
    )
    f2 = create_ubx_nav_pvt(
        np.array([10.01, 20.0, 50.5]), np.array([1.0, 0.0, 0.0]),
        np.array([2.5, 5.0]), epoch=2
    )
    parser = UBXParser()
    parser.add_data(f1 + f2)

    r1 = parser.parse_frame()
    r2 = parser.parse_frame()
    assert r1 is not None, "First frame not parsed"
    assert r2 is not None, "Second frame not parsed"
    assert r1[2] != r2[2], "Payloads should differ (different epoch)"


def test_ubx_short_payload_rejected():
    """A NAV-PVT payload shorter than 92 bytes returns None from parse_nav_pvt."""
    pvt = UBXParser.parse_nav_pvt(bytes(80))
    assert pvt is None, "Should return None for short payload"


def test_ubx_ned_conversion():
    """NED conversion of known lat/lon/alt produces correct position."""
    pvt = UBXNavPVT(
        iTOW=0, year=2026, month=4, day=20, hour=0, min=0, sec=0,
        valid=3, tAcc=100, nano=0, fixType=3, flags=0, numSV=12,
        lon=0,          # 0 degrees
        lat=int(1.0 * 1e7),  # 1 degree north
        height=1000,    # 1 metre (in mm)
        hMSL=1000,
        hAcc=2500, vAcc=5000,
        velN=10000,     # 10 m/s north (mm/s)
        velE=5000,      # 5 m/s east (mm/s)
        velD=0,
        gSpeed=0, heading=0, sAcc=50, headingAcc=36000, pDOP=100,
        flags2=0, reserved=0
    )
    pos, vel, acc = pvt.to_ned()

    # 1 degree north ≈ 111,319.5 m
    assert abs(pos[0] - 111319.5) < 10.0, f"North position error: {pos[0]}"
    # height=1000 mm = 1 m altitude; NED Down = -alt_m, so pos[2] ≈ -1.0
    assert approx(pos[2], -1.0, tol=0.01), f"Down (altitude) error: {pos[2]}"
    assert approx(vel[0], 10.0, tol=0.01), f"North velocity error: {vel[0]}"


def test_ubx_velocity_units():
    """Velocity mm/s → m/s conversion is exact."""
    pvt = UBXNavPVT(
        iTOW=0, year=2026, month=4, day=20,
        hour=0, min=0, sec=0, valid=3, tAcc=0, nano=0,
        fixType=3, flags=0, numSV=10,
        lon=0, lat=0, height=0, hMSL=0, hAcc=0, vAcc=0,
        velN=12500, velE=-3000, velD=500,
        gSpeed=0, heading=0, sAcc=0, headingAcc=0, pDOP=0,
        flags2=0, reserved=0
    )
    _, vel, _ = pvt.to_ned()
    assert approx(vel[0],  12.5,  tol=0.001), f"vN mismatch: {vel[0]}"
    assert approx(vel[1],  -3.0,  tol=0.001), f"vE mismatch: {vel[1]}"
    assert approx(vel[2],   0.5,  tol=0.001), f"vD mismatch: {vel[2]}"


for fn, name in [
    (test_ubx_generate_parse_roundtrip,   "UBX encode→decode roundtrip"),
    (test_ubx_checksum_valid,             "UBX valid checksum passes"),
    (test_ubx_checksum_corrupt_rejected,  "UBX corrupt byte fails checksum"),
    (test_ubx_partial_frame_waits,        "UBX partial frame: waits then parses"),
    (test_ubx_junk_before_sync,           "UBX junk prefix is discarded"),
    (test_ubx_two_consecutive_frames,     "UBX two back-to-back frames"),
    (test_ubx_short_payload_rejected,     "UBX short payload returns None"),
    (test_ubx_ned_conversion,             "UBX NED position conversion"),
    (test_ubx_velocity_units,             "UBX velocity mm/s → m/s"),
]:
    run(name, fn)


# ══════════════════════════════════════════════════════════════════════════════
# 2.  MPU-6000 IMU DRIVER
# ══════════════════════════════════════════════════════════════════════════════

print("\n╔═══════════════════════════════╗")
print("║  2.  MPU-6000 IMU DRIVER      ║")
print("╚═══════════════════════════════╝\n")


def test_imu_who_am_i():
    """Simulated WHO_AM_I returns 0x68 (MPU-6000 identity byte)."""
    driver = MPU6000Driver(simulate=True)
    data = driver.read_registers(MPU6000Register.WHO_AM_I, 1)
    assert len(data) == 1, "Should return 1 byte"
    assert data[0] == 0x68, f"WHO_AM_I expected 0x68, got 0x{data[0]:02X}"


def test_imu_measurement_shape():
    """get_measurement() returns correct array shapes."""
    driver = MPU6000Driver(simulate=True)
    meas = driver.get_measurement()
    assert isinstance(meas, IMUMeasurement), "Wrong return type"
    assert meas.accel_raw.shape == (3,), f"accel_raw shape: {meas.accel_raw.shape}"
    assert meas.gyro_raw.shape  == (3,), f"gyro_raw shape: {meas.gyro_raw.shape}"


def test_imu_physical_units_gravity():
    """At rest (true_accel = -g on Z), calibrated accel[2] ≈ -9.81 m/s²."""
    driver = MPU6000Driver(simulate=True)
    driver.true_accel = np.array([0.0, 0.0, -9.81])

    samples = []
    for _ in range(100):
        meas = driver.get_measurement()
        a, _ = meas.to_physical_units()
        samples.append(a)

    mean_az = np.mean([s[2] for s in samples])
    assert abs(mean_az - (-9.81)) < 0.2, f"Gravity not ≈ -9.81: {mean_az:.4f}"


def test_imu_gyro_units():
    """At rest (gyro=0), gyro calibrated output ≈ 0 rad/s."""
    driver = MPU6000Driver(simulate=True)
    driver.true_gyro = np.array([0.0, 0.0, 0.0])

    samples = []
    for _ in range(100):
        meas = driver.get_measurement()
        _, g = meas.to_physical_units()
        samples.append(g)

    mean_gyro = np.mean(samples, axis=0)
    assert np.all(np.abs(mean_gyro) < 0.005), f"Gyro noise too large: {mean_gyro}"


def test_imu_timestamps_monotonic():
    """Successive measurement timestamps increase monotonically."""
    driver = MPU6000Driver(simulate=True)
    ts = [driver.get_measurement().timestamp_ms for _ in range(5)]
    for i in range(1, len(ts)):
        assert ts[i] > ts[i-1], f"Timestamps not monotonic: {ts}"


def test_imu_bias_subtracted():
    """set_bias + to_physical_units removes applied bias."""
    driver = MPU6000Driver(simulate=True)
    driver.true_accel = np.array([0.0, 0.0, 0.0])  # zero motion
    known_bias = np.array([0.1, -0.2, 0.3])
    driver.accel_bias = np.array([0.0, 0.0, 0.0])

    # Collect raw mean
    raw_samples = []
    for _ in range(200):
        meas = driver.get_measurement()
        a, _ = meas.to_physical_units(accel_bias=np.zeros(3))
        raw_samples.append(a)
    raw_mean = np.mean(raw_samples, axis=0)

    # Apply bias equal to raw mean
    driver.set_bias(raw_mean, np.zeros(3))

    # After bias correction, mean should be near zero
    corrected = []
    for _ in range(200):
        meas = driver.get_measurement()
        a, _ = meas.to_physical_units(accel_bias=driver.accel_bias)
        corrected.append(a)
    corrected_mean = np.mean(corrected, axis=0)
    assert np.all(np.abs(corrected_mean) < 0.1), f"Bias not removed: {corrected_mean}"


def test_imu_factory_function():
    """create_imu_driver() with bias config returns calibrated driver."""
    config = {
        'type': 'mpu6000',
        'simulate': True,
        'accel_bias': [0.01, -0.02, 0.05],
        'gyro_bias': [0.001, -0.001, 0.0],
    }
    driver = create_imu_driver(config)
    assert isinstance(driver, MPU6000Driver), "Wrong type"
    assert approx_array(driver.accel_bias, [0.01, -0.02, 0.05], tol=1e-6)
    assert approx_array(driver.gyro_bias, [0.001, -0.001, 0.0], tol=1e-6)


def test_imu_scale_factors():
    """Raw counts round-trip through scale factor correctly."""
    meas = IMUMeasurement(
        timestamp_ms=0.0,
        accel_raw=np.array([2048, 0, 0], dtype=np.int16),
        gyro_raw=np.array([0, 0, 0],     dtype=np.int16),
        temp_raw=0,
    )
    a, g = meas.to_physical_units()
    # 2048 counts at 1/2048 m/s² per count = 1.0 m/s²
    expected_ax = 2048 * meas.accel_scale
    assert approx(a[0], expected_ax, tol=1e-6), f"Accel scale wrong: {a[0]} vs {expected_ax}"


def test_imu_register_read_length():
    """Reading 14 bytes from ACCEL_XOUT_H returns exactly 14 bytes."""
    driver = MPU6000Driver(simulate=True)
    data = driver.read_registers(MPU6000Register.ACCEL_XOUT_H, 14)
    assert len(data) == 14, f"Expected 14 bytes, got {len(data)}"


for fn, name in [
    (test_imu_who_am_i,              "IMU WHO_AM_I = 0x68"),
    (test_imu_measurement_shape,     "IMU measurement array shapes"),
    (test_imu_physical_units_gravity,"IMU gravity ≈ -9.81 m/s² at rest"),
    (test_imu_gyro_units,            "IMU gyro near zero at rest"),
    (test_imu_timestamps_monotonic,  "IMU timestamps monotonically increase"),
    (test_imu_bias_subtracted,       "IMU bias subtracted from measurements"),
    (test_imu_factory_function,      "IMU create_imu_driver with bias config"),
    (test_imu_scale_factors,         "IMU raw-count scale factor correct"),
    (test_imu_register_read_length,  "IMU register read length = 14 bytes"),
]:
    run(name, fn)


# ══════════════════════════════════════════════════════════════════════════════
# 3.  MAVLINK FRAMER & CSV LOGGER
# ══════════════════════════════════════════════════════════════════════════════

print("\n╔═══════════════════════════════╗")
print("║  3.  MAVLINK / CSV            ║")
print("╚═══════════════════════════════╝\n")


def _parse_mavlink_frame(frame: bytes):
    """Minimal MAVLink v1 frame parser → (stx, len, seq, sysid, compid, msgid, payload, crc)."""
    stx, payload_len, seq, sysid, compid, msgid = struct.unpack('<6B', frame[:6])
    payload = frame[6:6 + payload_len]
    crc = struct.unpack('<H', frame[6 + payload_len:])[0]
    return stx, payload_len, seq, sysid, compid, msgid, payload, crc


def test_mav_stx_byte():
    """Every frame starts with STX byte 0xFE."""
    framer = MAVLinkFramer()
    frame = framer.create_local_position_ned(0, 0, -50, 10, 0, 0)
    assert frame[0] == 0xFE, f"STX mismatch: 0x{frame[0]:02X}"


def test_mav_frame_length_field():
    """Frame LEN byte equals actual payload length."""
    framer = MAVLinkFramer()
    frame = framer.create_global_position_int(51.5, -0.1, 50.0, 10.0, 0.0, 0.0)
    stx, payload_len, *_ = _parse_mavlink_frame(frame)
    assert len(frame) == 6 + payload_len + 2, "Total frame size mismatch"


def test_mav_system_component_id():
    """User-configured sysid / compid appear in the frame."""
    framer = MAVLinkFramer(system_id=7, component_id=42)
    frame = framer.create_attitude(0.1, 0.05, 0.2, 0.0, 0.0, 0.01)
    _, _, _, sysid, compid, *_ = _parse_mavlink_frame(frame)
    assert sysid   == 7,  f"sysid mismatch: {sysid}"
    assert compid  == 42, f"compid mismatch: {compid}"


def test_mav_sequence_increments():
    """Sequence byte increments by 1 with each message."""
    framer = MAVLinkFramer()
    seqs = []
    for _ in range(5):
        frame = framer.create_local_position_ned(0, 0, -50, 0, 0, 0)
        _, _, seq, *_ = _parse_mavlink_frame(frame)
        seqs.append(seq)
    for i in range(1, len(seqs)):
        assert seqs[i] == seqs[i-1] + 1, f"Sequence gap at index {i}: {seqs}"


def test_mav_global_position_int_msg_id():
    """GLOBAL_POSITION_INT has message ID 33."""
    framer = MAVLinkFramer()
    frame = framer.create_global_position_int(51.5, -0.1, 50.0, 0, 0, 0)
    _, _, _, _, _, msgid, *_ = _parse_mavlink_frame(frame)
    assert msgid == MAVLinkMessageId.GLOBAL_POSITION_INT, f"msg_id = {msgid}"


def test_mav_local_position_ned_msg_id():
    """LOCAL_POSITION_NED has message ID 32."""
    framer = MAVLinkFramer()
    frame = framer.create_local_position_ned(10, 20, -50, 1, 2, 0)
    _, _, _, _, _, msgid, *_ = _parse_mavlink_frame(frame)
    assert msgid == MAVLinkMessageId.LOCAL_POSITION_NED, f"msg_id = {msgid}"


def test_mav_attitude_msg_id():
    """ATTITUDE has message ID 30."""
    framer = MAVLinkFramer()
    frame = framer.create_attitude(0.1, 0.0, 1.57, 0, 0, 0)
    _, _, _, _, _, msgid, *_ = _parse_mavlink_frame(frame)
    assert msgid == MAVLinkMessageId.ATTITUDE, f"msg_id = {msgid}"


def test_mav_crc_nonzero():
    """CRC is nonzero for a typical message."""
    framer = MAVLinkFramer()
    frame = framer.create_global_position_int(51.5074, -0.1278, 50.0, 10.0, 0.0, 0.0)
    *_, crc = _parse_mavlink_frame(frame)
    assert crc != 0, "CRC should not be zero"


def test_mav_crc_changes_with_payload():
    """Different latitude produces different CRC."""
    framer1 = MAVLinkFramer()
    framer2 = MAVLinkFramer()
    f1 = framer1.create_global_position_int(51.5, -0.1, 50.0, 0, 0, 0)
    f2 = framer2.create_global_position_int(52.5, -0.1, 50.0, 0, 0, 0)
    *_, crc1 = _parse_mavlink_frame(f1)
    *_, crc2 = _parse_mavlink_frame(f2)
    assert crc1 != crc2, "CRCs should differ for different payloads"


def test_mav_global_position_payload_size():
    """GLOBAL_POSITION_INT payload is 28 bytes."""
    framer = MAVLinkFramer()
    frame = framer.create_global_position_int(0, 0, 0, 0, 0, 0)
    _, payload_len, *_, payload, _ = _parse_mavlink_frame(frame)
    assert payload_len == 28, f"Expected 28-byte payload, got {payload_len}"
    assert len(payload) == 28


def test_mav_udp_send_receive():
    """MAVLinkUDPTransport sends bytes that arrive at a listening socket."""
    # Bind a server socket on an ephemeral port
    server = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    server.bind(("127.0.0.1", 0))
    port = server.getsockname()[1]
    server.settimeout(1.0)

    framer    = MAVLinkFramer()
    transport = MAVLinkUDPTransport(host="127.0.0.1", port=port)
    frame     = framer.create_local_position_ned(10, 20, -50, 1, 2, 0)

    transport.send(frame)
    try:
        data, _ = server.recvfrom(256)
        assert data == frame, "Received data does not match sent frame"
    finally:
        server.close()
        transport.close()


def test_csv_header_columns():
    """CSV log header contains expected column names."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
        tmp = f.name
    try:
        logger = NavigationLogger(tmp)
        logger.open()
        logger.log_filter_state(
            epoch=0,
            pos_ned=np.array([1.0, 2.0, -50.0]),
            vel_ned=np.array([10.0, 0.0, 0.0]),
            attitude=np.zeros(3),
            covariance=np.eye(15),
        )
        logger.close()

        with open(tmp, newline='') as f:
            reader = csv.reader(f)
            header = next(reader)

        required = ['epoch', 'pos_N', 'pos_E', 'pos_D',
                    'vel_N', 'vel_E', 'vel_D', 'P00', 'P1414']
        for col in required:
            assert col in header, f"Missing column: {col}"
    finally:
        os.unlink(tmp)


def test_csv_values_round_trip():
    """Logged position and velocity values match what was passed in."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
        tmp = f.name
    try:
        logger = NavigationLogger(tmp)
        logger.open()

        pos  = np.array([123.4, -56.7, -100.0])
        vel  = np.array([15.5, -3.2, 0.8])
        att  = np.array([0.01, 0.02, 1.57])
        cov  = np.eye(15) * 0.5

        logger.log_filter_state(
            epoch=42, pos_ned=pos, vel_ned=vel,
            attitude=att, covariance=cov,
        )
        logger.close()

        with open(tmp, newline='') as f:
            reader = csv.DictReader(f)
            row = next(reader)

        assert int(row['epoch'])   == 42
        assert approx(float(row['pos_N']),  123.4,  1e-4)
        assert approx(float(row['pos_E']), -56.7,   1e-4)
        assert approx(float(row['pos_D']), -100.0,  1e-4)
        assert approx(float(row['vel_N']),  15.5,   1e-4)
        assert approx(float(row['P00']),    0.5,    1e-6)
    finally:
        os.unlink(tmp)


def test_csv_innovation_columns():
    """When innovation is passed, innovation columns appear in CSV."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
        tmp = f.name
    try:
        logger = NavigationLogger(tmp)
        logger.open()
        innov = np.array([0.1, -0.2, 0.3, 0.01, -0.01, 0.005])
        logger.log_filter_state(
            epoch=1, pos_ned=np.zeros(3), vel_ned=np.zeros(3),
            attitude=np.zeros(3), covariance=np.eye(15),
            gps_innovation=innov,
        )
        logger.close()

        with open(tmp, newline='') as f:
            reader = csv.DictReader(f)
            row = next(reader)

        assert 'innov_0' in row, "innov_0 column missing"
        assert approx(float(row['innov_0']), 0.1,  1e-4)
        assert approx(float(row['innov_5']), 0.005, 1e-5)
    finally:
        os.unlink(tmp)


def test_csv_multiple_rows():
    """Multiple log_filter_state calls produce matching number of rows."""
    n_rows = 10
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
        tmp = f.name
    try:
        logger = NavigationLogger(tmp)
        logger.open()
        for i in range(n_rows):
            logger.log_filter_state(
                epoch=i, pos_ned=np.array([float(i), 0, -50]),
                vel_ned=np.zeros(3), attitude=np.zeros(3),
                covariance=np.eye(15),
            )
        logger.close()

        with open(tmp, newline='') as f:
            rows = list(csv.reader(f))
        # rows[0] is header, rows[1:] are data
        assert len(rows) == n_rows + 1, f"Expected {n_rows} data rows, got {len(rows)-1}"
    finally:
        os.unlink(tmp)


for fn, name in [
    (test_mav_stx_byte,                   "MAVLink STX byte = 0xFE"),
    (test_mav_frame_length_field,         "MAVLink LEN field matches payload"),
    (test_mav_system_component_id,        "MAVLink sysid/compid in frame"),
    (test_mav_sequence_increments,        "MAVLink sequence increments +1"),
    (test_mav_global_position_int_msg_id, "MAVLink GLOBAL_POSITION_INT id=33"),
    (test_mav_local_position_ned_msg_id,  "MAVLink LOCAL_POSITION_NED id=32"),
    (test_mav_attitude_msg_id,            "MAVLink ATTITUDE id=30"),
    (test_mav_crc_nonzero,                "MAVLink CRC is non-zero"),
    (test_mav_crc_changes_with_payload,   "MAVLink CRC differs with different payload"),
    (test_mav_global_position_payload_size,"MAVLink GLOBAL_POSITION payload = 28 bytes"),
    (test_mav_udp_send_receive,           "MAVLink UDP send→receive loopback"),
    (test_csv_header_columns,             "CSV header has required columns"),
    (test_csv_values_round_trip,          "CSV pos/vel values round-trip exactly"),
    (test_csv_innovation_columns,         "CSV innovation columns present when supplied"),
    (test_csv_multiple_rows,              "CSV N rows logged = N data rows in file"),
]:
    run(name, fn)


# ══════════════════════════════════════════════════════════════════════════════
# 4.  YAML CONFIG LOADER
# ══════════════════════════════════════════════════════════════════════════════

print("\n╔═══════════════════════════════╗")
print("║  4.  YAML CONFIG LOADER       ║")
print("╚═══════════════════════════════╝\n")


def test_config_defaults_load():
    """ConfigManager() with no file provides correct defaults."""
    cfg = ConfigManager()
    assert cfg.get('imu', 'sample_rate_hz') == 100
    assert cfg.get('gps', 'position_accuracy_m') == 2.5
    assert cfg.get('output', 'csv_file') == 'navigation_log.csv'


def test_config_nested_key_access():
    """Deep nested get() works with dot-path style."""
    cfg = ConfigManager()
    hz = cfg.get('imu', 'sample_rate_hz')
    assert hz == 100, f"sample_rate_hz = {hz}"

    noise = cfg.get('imu', 'accel_noise_density')
    assert approx(noise, 0.5e-3, tol=1e-6), f"accel_noise_density = {noise}"


def test_config_missing_key_returns_default():
    """Accessing a nonexistent key returns the supplied default."""
    cfg = ConfigManager()
    val = cfg.get('nonexistent', 'key', default=42)
    assert val == 42, f"Default not returned: {val}"


def test_config_yaml_roundtrip():
    """Exporting to YAML and re-importing produces identical values."""
    import yaml
    cfg = ConfigManager()
    yaml_str = cfg.to_yaml()
    loaded = yaml.safe_load(yaml_str)
    assert loaded['imu']['sample_rate_hz'] == 100
    assert loaded['gps']['position_accuracy_m'] == 2.5


def test_config_yaml_file_override():
    """User YAML file overrides only specified keys, leaves others at default."""
    import yaml
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        yaml.dump({'imu': {'sample_rate_hz': 200}}, f)
        tmp = f.name
    try:
        cfg = ConfigManager(tmp)
        assert cfg.get('imu', 'sample_rate_hz') == 200, "Override not applied"
        assert approx(cfg.get('imu', 'accel_noise_density'), 0.5e-3, 1e-6), \
            "Default overwritten unexpectedly"
    finally:
        os.unlink(tmp)


def test_config_validation_passes_default():
    """The default configuration passes validate_config()."""
    cfg = ConfigManager()
    result = validate_config(cfg.to_dict())
    assert result is True, "Default config should be valid"


def test_config_validation_rejects_bad_noise():
    """accel_noise_density ≥ 1.0 should raise ValueError."""
    import copy, yaml
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        yaml.dump({'imu': {'accel_noise_density': 5.0}}, f)
        tmp = f.name
    try:
        cfg = ConfigManager(tmp)
        try:
            validate_config(cfg.to_dict())
            assert False, "Should have raised ValueError"
        except ValueError:
            pass
    finally:
        os.unlink(tmp)


def test_config_validation_rejects_bad_gps_accuracy():
    """GPS position_accuracy_m = 0.001 (too small) should raise ValueError."""
    import yaml
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        yaml.dump({'gps': {'position_accuracy_m': 0.001}}, f)
        tmp = f.name
    try:
        cfg = ConfigManager(tmp)
        try:
            validate_config(cfg.to_dict())
            assert False, "Should have raised ValueError"
        except ValueError:
            pass
    finally:
        os.unlink(tmp)


def test_config_missing_file_raises():
    """Passing a non-existent file path raises FileNotFoundError."""
    try:
        ConfigManager("/nonexistent/path/config.yaml")
        assert False, "Should have raised FileNotFoundError"
    except FileNotFoundError:
        pass


def test_config_create_default_file():
    """create_default_config_file() writes a readable YAML file."""
    import yaml
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "default.yaml")
        create_default_config_file(path)
        assert os.path.exists(path), "File not created"
        with open(path) as f:
            content = f.read()
        assert 'imu' in content, "imu section missing from file"
        assert 'gps' in content, "gps section missing from file"


def test_config_to_dict_is_deep_copy():
    """to_dict() returns an independent copy; modifying it does not mutate config."""
    cfg = ConfigManager()
    d = cfg.to_dict()
    d['imu']['sample_rate_hz'] = 9999
    assert cfg.get('imu', 'sample_rate_hz') == 100, "to_dict() not a deep copy"


for fn, name in [
    (test_config_defaults_load,                 "Config default values load correctly"),
    (test_config_nested_key_access,             "Config nested key access works"),
    (test_config_missing_key_returns_default,   "Config missing key returns default"),
    (test_config_yaml_roundtrip,                "Config YAML export/import roundtrip"),
    (test_config_yaml_file_override,            "Config YAML file overrides specified keys"),
    (test_config_validation_passes_default,     "Config validation passes for defaults"),
    (test_config_validation_rejects_bad_noise,  "Config validation rejects bad accel noise"),
    (test_config_validation_rejects_bad_gps_accuracy, "Config validation rejects bad GPS accuracy"),
    (test_config_missing_file_raises,           "Config missing file raises FileNotFoundError"),
    (test_config_create_default_file,           "Config create_default_config_file writes YAML"),
    (test_config_to_dict_is_deep_copy,          "Config to_dict() is deep copy"),
]:
    run(name, fn)


# ══════════════════════════════════════════════════════════════════════════════
# 5.  END-TO-END INTEGRATION PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

print("\n╔═══════════════════════════════╗")
print("║  5.  END-TO-END PIPELINE      ║")
print("╚═══════════════════════════════╝\n")

def _make_filter():
    imu_cfg = type('obj', (object,), {
        'accel_noise_density': 0.5e-3,
        'gyro_noise_density': 30e-3,
        'accel_bias_stability': 0.1,
        'gyro_bias_stability': 0.001,
        'sample_rate_hz': 100,
    })()
    gps_cfg = type('obj', (object,), {
        'pos_noise_1sigma_m': 2.5,
        'vel_noise_1sigma_ms': 0.1,
        'pos_vertical_factor': 2.0,
        'update_rate_hz': 5,
    })()
    return NavigationFilter(
        position_ned=np.array([0.0, 0.0, -50.0]),
        velocity_ned=np.array([10.0, 0.0, 0.0]),
        imu=imu_cfg, gps=gps_cfg,
    )


def test_pipeline_ubx_to_filter():
    """UBX frame → parse → filter GPS update: position updates after feed."""
    rng    = np.random.RandomState(0)
    filt   = _make_filter()
    parser = UBXParser()

    pos_lla = np.array([0.0, 0.0, 50.0])   # equator, 50 m alt
    vel_ned = np.array([10.0, 0.0, 0.0])

    raw = create_ubx_nav_pvt(pos_lla, vel_ned, np.array([2.5, 5.0]), epoch=0)
    parser.add_data(raw)
    result = parser.parse_frame()
    assert result is not None

    _, _, payload = result
    pvt = UBXParser.parse_nav_pvt(payload)
    pos_ned_gps, vel_gps, _ = pvt.to_ned()

    nav = filt.update_gps(pos_ned_gps, vel_gps)
    assert nav is not None
    assert np.all(np.isfinite(nav.position_ned))


def test_pipeline_imu_to_csv():
    """IMU driver → filter push_imu × 50 → CSV log: 50 entries written."""
    rng    = np.random.RandomState(1)
    filt   = _make_filter()
    driver = MPU6000Driver(simulate=True)
    driver.true_accel = np.array([0.0, 0.0, -GRAVITY])

    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
        tmp = f.name
    try:
        logger = NavigationLogger(tmp)
        logger.open()

        for i in range(50):
            meas = driver.get_measurement()
            a, g = meas.to_physical_units(driver.accel_bias, driver.gyro_bias)
            filt.push_imu(a, g, dt=0.01)

            # Log every 10th sample
            if i % 10 == 0:
                logger.log_filter_state(
                    epoch=i,
                    pos_ned=filt.position_ned,
                    vel_ned=filt.velocity_ned,
                    attitude=filt.attitude_ned,
                    covariance=filt.P,
                )

        logger.close()

        with open(tmp, newline='') as f:
            rows = list(csv.reader(f))
        # header + 5 data rows (0, 10, 20, 30, 40)
        assert len(rows) == 6, f"Expected 6 rows (1 header + 5 data), got {len(rows)}"
    finally:
        os.unlink(tmp)


def test_pipeline_full_50_epochs():
    """Full 50-epoch GPS+IMU pipeline: final error < 5 m from truth."""
    rng    = np.random.RandomState(7)
    filt   = _make_filter()
    driver = MPU6000Driver(simulate=True)
    driver.true_accel = np.array([0.0, 0.0, -GRAVITY])

    true_pos = np.array([0.0, 0.0, -50.0])
    true_vel = np.array([10.0, 0.0, 0.0])
    errors   = []

    for epoch in range(50):
        for _ in range(20):
            a_true = np.array([0.0, 0.0, -GRAVITY])
            driver.true_accel = a_true
            meas = driver.get_measurement()
            a, g = meas.to_physical_units(driver.accel_bias, driver.gyro_bias)
            filt.push_imu(a, g, dt=0.01)
            true_pos += true_vel * 0.01  # constant velocity

        gps_pos = true_pos + rng.randn(3) * np.array([2.5, 2.5, 5.0])
        gps_vel = true_vel + rng.randn(3) * 0.1
        nav = filt.update_gps(gps_pos, gps_vel)
        errors.append(np.linalg.norm(nav.position_ned - true_pos))

    mean_err = np.mean(errors[-10:])
    assert mean_err < 5.0, f"Final mean error too large: {mean_err:.2f} m"


def test_pipeline_mavlink_sequence_50_frames():
    """50 consecutive MAVLink frames have continuous sequence numbers (0–49)."""
    framer = MAVLinkFramer()
    seqs   = []
    for i in range(50):
        frame = framer.create_local_position_ned(
            float(i), 0.0, -50.0, 10.0, 0.0, 0.0
        )
        _, _, seq, *_ = _parse_mavlink_frame(frame)
        seqs.append(seq)

    for i in range(1, len(seqs)):
        assert seqs[i] == (seqs[i-1] + 1) % 256, \
            f"Sequence discontinuity at frame {i}: {seqs[i-1]}→{seqs[i]}"


def test_pipeline_config_driven_filter_init():
    """DronewarpNavigationSystem initialises from default config and runs 10 epochs."""
    from dronewarp_integrated import DronewarpNavigationSystem
    sys_nav = DronewarpNavigationSystem()

    rng = np.random.RandomState(3)
    for epoch in range(10):
        for _ in range(20):
            sys_nav.filter.push_imu(
                np.array([0.0, 0.0, -GRAVITY]) + rng.randn(3) * 0.5e-3,
                rng.randn(3) * 1e-4,
                dt=0.01,
            )
        pos_true = sys_nav.filter.position_ned + rng.randn(3) * 2.5
        vel_true = sys_nav.filter.velocity_ned + rng.randn(3) * 0.1
        sys_nav.filter.update_gps(pos_true, vel_true)

    assert np.all(np.isfinite(sys_nav.filter.position_ned)), "Filter NaN after 10 epochs"


def test_pipeline_csv_matches_filter_output():
    """Logged CSV pos_N matches the NavigationResult returned by update_gps."""
    rng  = np.random.RandomState(5)
    filt = _make_filter()
    true_pos = np.array([0.0, 0.0, -50.0])
    true_vel = np.array([10.0, 0.0, 0.0])

    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
        tmp = f.name
    try:
        logger = NavigationLogger(tmp)
        logger.open()

        for epoch in range(5):
            for _ in range(20):
                filt.push_imu(
                    np.array([0.0, 0.0, -GRAVITY]) + rng.randn(3) * 0.5e-3,
                    rng.randn(3) * 1e-4, dt=0.01,
                )
                true_pos += true_vel * 0.01

            gps_pos = true_pos + rng.randn(3) * 2.5
            gps_vel = true_vel + rng.randn(3) * 0.1
            nav = filt.update_gps(gps_pos, gps_vel)

            logger.log_filter_state(
                epoch=epoch,
                pos_ned=nav.position_ned,
                vel_ned=nav.velocity_ned,
                attitude=nav.attitude_ned,
                covariance=nav.covariance,
                gps_innovation=nav.innovation,
            )

        logger.close()

        with open(tmp, newline='') as f:
            rows = list(csv.DictReader(f))

        # pos_N from last row should match current filter state
        last_pos_n = float(rows[-1]['pos_N'])
        assert approx(last_pos_n, filt.position_ned[0], tol=1e-3), \
            f"CSV pos_N {last_pos_n:.4f} ≠ filter {filt.position_ned[0]:.4f}"
    finally:
        os.unlink(tmp)


def test_pipeline_ubx_multi_epoch():
    """10 UBX frames, each fed through parser → filter: all parse successfully."""
    parser = UBXParser()
    filt   = _make_filter()
    rng    = np.random.RandomState(9)

    pos_lla = np.array([0.0, 0.0, 50.0])
    vel_ned = np.array([10.0, 0.0, 0.0])

    for epoch in range(10):
        pos_lla[0] += vel_ned[0] / 111319.5 * 0.2  # advance north
        frame = create_ubx_nav_pvt(pos_lla, vel_ned, np.array([2.5, 5.0]), epoch=epoch)
        parser.add_data(frame)
        result = parser.parse_frame()
        assert result is not None, f"Frame {epoch} not parsed"

        _, _, payload = result
        pvt = UBXParser.parse_nav_pvt(payload)
        assert pvt is not None

        gps_pos, gps_vel, _ = pvt.to_ned()
        for _ in range(20):
            filt.push_imu(
                np.array([0.0, 0.0, -GRAVITY]) + rng.randn(3) * 0.5e-3,
                rng.randn(3) * 1e-4, dt=0.01,
            )
        nav = filt.update_gps(gps_pos, gps_vel)
        assert np.all(np.isfinite(nav.position_ned)), \
            f"Filter state non-finite at epoch {epoch}"


for fn, name in [
    (test_pipeline_ubx_to_filter,           "Pipeline: UBX frame → parse → filter update"),
    (test_pipeline_imu_to_csv,              "Pipeline: IMU driver → filter → CSV (50 IMU samples)"),
    (test_pipeline_full_50_epochs,          "Pipeline: 50-epoch GPS+IMU → error < 5 m"),
    (test_pipeline_mavlink_sequence_50_frames, "Pipeline: 50 MAVLink frames sequential"),
    (test_pipeline_config_driven_filter_init,  "Pipeline: config-driven filter init + 10 epochs"),
    (test_pipeline_csv_matches_filter_output,  "Pipeline: CSV pos_N matches filter output"),
    (test_pipeline_ubx_multi_epoch,            "Pipeline: 10 UBX epochs parse + filter OK"),
]:
    run(name, fn)


# ══════════════════════════════════════════════════════════════════════════════
# SUMMARY
# ══════════════════════════════════════════════════════════════════════════════

total = len(passed) + len(failed)
print(f"\n╔{'═'*62}╗")
print(f"║{'  I/O TEST SUMMARY':^62}║")
print(f"╚{'═'*62}╝")
print(f"  Total  : {total}")
print(f"  Passed : {len(passed)} ✅")
print(f"  Failed : {len(failed)} ❌")

if failed:
    print("\n  Failed tests:")
    for name, reason in failed:
        print(f"    ❌  {name}")
        print(f"        → {reason}")
    sys.exit(1)
else:
    print("\n  🏆 ALL I/O TESTS PASSED")
    sys.exit(0)
