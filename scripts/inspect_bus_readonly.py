#!/usr/bin/env python3
"""Strictly read-only STS3215 bus diagnostic & latency benchmark (Torque_Enable=0).

NEVER writes any register on the bus. Reads full EEPROM limits, voltage limits,
PID gains, homing offsets, current proprioceptive telemetry (position, speed,
signed 10-bit load, voltage, temperature, current), and benchmarks SyncRead rate.
"""

from __future__ import annotations

import json
import pathlib
import sys
import time
from typing import Any

import scservo_sdk as scs

PORT_DEFAULT = "/dev/tty.usbmodem5AB90651211"
BODY_JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
)
ALL_MOTORS = BODY_JOINTS + ("gripper",)
MOTOR_IDS = {name: idx for idx, name in enumerate(ALL_MOTORS, start=1)}

# STS3215 register map (Protocol 0, 1 Mbps)
REG_MODEL = 3             # 2B
REG_MIN_POS = 9           # 2B
REG_MAX_POS = 11          # 2B
REG_MAX_TEMP = 13         # 1B
REG_MAX_VOLT = 14         # 1B (0.1V)
REG_MIN_VOLT = 15         # 1B (0.1V)
REG_MAX_TORQUE = 16       # 2B
REG_P_COEFF = 21          # 1B
REG_D_COEFF = 22          # 1B
REG_I_COEFF = 23          # 1B
REG_PROT_CURRENT = 28     # 2B
REG_HOMING_OFFSET = 31    # 2B (sign bit 11)
REG_OP_MODE = 33          # 1B
REG_OVERLOAD_TORQUE = 36  # 1B
REG_TORQUE_ENABLE = 40    # 1B
REG_PRESENT_POS = 56      # 2B
REG_PRESENT_SPEED = 58    # 2B (sign bit 15)
REG_PRESENT_LOAD = 60     # 2B (sign bit 10, 10-bit mag 0..1023)
REG_PRESENT_VOLT = 62     # 1B (0.1V)
REG_PRESENT_TEMP = 63     # 1B (deg C)
REG_PRESENT_STATUS = 65   # 1B
REG_MOVING = 66           # 1B
REG_PRESENT_CURRENT = 69  # 2B (6.5 mA/unit)


def decode_sign_mag(raw: int, sign_bit: int) -> int:
    mag = int(raw) & ((1 << sign_bit) - 1)
    return -mag if (int(raw) & (1 << sign_bit)) else mag


def read1(ph: Any, pk: Any, mid: int, addr: int) -> int:
    for _ in range(5):
        val, res, _ = pk.read1ByteTxRx(ph, mid, addr)
        if res == scs.COMM_SUCCESS:
            return int(val)
        time.sleep(0.002)
    raise RuntimeError(f"read1 failed ID={mid} addr={addr}")


def read2(ph: Any, pk: Any, mid: int, addr: int) -> int:
    for _ in range(5):
        val, res, _ = pk.read2ByteTxRx(ph, mid, addr)
        if res == scs.COMM_SUCCESS:
            return int(val)
        time.sleep(0.002)
    raise RuntimeError(f"read2 failed ID={mid} addr={addr}")


def main() -> None:
    port = sys.argv[1] if len(sys.argv) > 1 else PORT_DEFAULT
    ph = scs.PortHandler(port)
    pk = scs.PacketHandler(0)
    if not ph.openPort():
        raise RuntimeError(f"Failed to open {port}")
    if not ph.setBaudRate(1_000_000):
        ph.closePort()
        raise RuntimeError(f"Failed to set 1 Mbps on {port}")

    report: dict[str, Any] = {
        "port": port,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "motors": {},
        "sync_read_benchmark": {},
    }

    try:
        for name, mid in MOTOR_IDS.items():
            r_min = read2(ph, pk, mid, REG_MIN_POS)
            r_max = read2(ph, pk, mid, REG_MAX_POS)
            hoff = decode_sign_mag(read2(ph, pk, mid, REG_HOMING_OFFSET), 11)
            pos = read2(ph, pk, mid, REG_PRESENT_POS)
            spd_raw = read2(ph, pk, mid, REG_PRESENT_SPEED)
            load_raw = read2(ph, pk, mid, REG_PRESENT_LOAD)
            volt = round(read1(ph, pk, mid, REG_PRESENT_VOLT) / 10.0, 1)
            temp = read1(ph, pk, mid, REG_PRESENT_TEMP)
            curr_raw = read2(ph, pk, mid, REG_PRESENT_CURRENT)
            torque_en = read1(ph, pk, mid, REG_TORQUE_ENABLE)
            op_mode = read1(ph, pk, mid, REG_OP_MODE)
            model = read2(ph, pk, mid, REG_MODEL)
            min_v = round(read1(ph, pk, mid, REG_MIN_VOLT) / 10.0, 1)
            max_v = round(read1(ph, pk, mid, REG_MAX_VOLT) / 10.0, 1)
            max_t = read1(ph, pk, mid, REG_MAX_TEMP)
            p_c = read1(ph, pk, mid, REG_P_COEFF)
            i_c = read1(ph, pk, mid, REG_I_COEFF)
            d_c = read1(ph, pk, mid, REG_D_COEFF)
            max_tq = read2(ph, pk, mid, REG_MAX_TORQUE)
            prot_cur = read2(ph, pk, mid, REG_PROT_CURRENT)
            ovl_tq = read1(ph, pk, mid, REG_OVERLOAD_TORQUE)
            status = read1(ph, pk, mid, REG_PRESENT_STATUS)

            mid_tick = 0.5 * (r_min + r_max)
            span_deg = round((r_max - r_min) * 360.0 / 4095.0, 2)
            if name != "gripper":
                deg = round((pos - mid_tick) * 360.0 / 4095.0, 2)
                lo_deg = round((r_min - mid_tick) * 360.0 / 4095.0, 2)
                hi_deg = round((r_max - mid_tick) * 360.0 / 4095.0, 2)
            else:
                deg = round(((pos - r_min) / max(r_max - r_min, 1)) * 100.0, 2)
                lo_deg, hi_deg = 0.0, 100.0

            report["motors"][name] = {
                "id": mid,
                "model": model,
                "torque_enable": torque_en,
                "op_mode": op_mode,
                "voltage_v": volt,
                "voltage_limits_v": [min_v, max_v],
                "temp_c": temp,
                "max_temp_c": max_t,
                "status_flags": status,
                "pid": {"P": p_c, "I": i_c, "D": d_c},
                "limits_eeprom": {
                    "max_torque": max_tq,
                    "prot_current": prot_cur,
                    "overload_torque": ovl_tq,
                },
                "calibration": {
                    "range_min": r_min,
                    "range_max": r_max,
                    "homing_offset": hoff,
                    "span_deg": span_deg,
                },
                "present": {
                    "pos_tick": pos,
                    "pos_deg_or_pct": deg,
                    "bounds_deg_or_pct": [lo_deg, hi_deg],
                    "in_range": (r_min <= pos <= r_max),
                    "speed_signed": decode_sign_mag(spd_raw, 15),
                    "load_signed": decode_sign_mag(load_raw, 10),
                    "load_mag": load_raw & 0x3FF,
                    "current_ma": round(curr_raw * 6.5, 1),
                },
            }

        # Benchmark contiguous 15-byte block read (addr 56..70: Pos, Spd, Load, Volt, Temp, Async, Status, Moving, GoalCurr, PresentCurr)
        # using GroupSyncRead!
        gsr = scs.GroupSyncRead(ph, pk, REG_PRESENT_POS, 15)
        for mid in MOTOR_IDS.values():
            gsr.addParam(mid)

        n_iters = 50
        sync_times_ms = []
        sync_ok = 0
        for _ in range(n_iters):
            t0 = time.perf_counter()
            res = gsr.txRxPacket()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if res == scs.COMM_SUCCESS:
                ok_all = all(
                    gsr.isAvailable(mid, REG_PRESENT_POS, 15)
                    for mid in MOTOR_IDS.values()
                )
                if ok_all:
                    sync_ok += 1
                    sync_times_ms.append(dt_ms)

        if sync_times_ms:
            sync_times_ms.sort()
            report["sync_read_benchmark"] = {
                "block_bytes_per_motor": 15,
                "iters": n_iters,
                "success_count": sync_ok,
                "mean_ms": round(sum(sync_times_ms) / len(sync_times_ms), 3),
                "p50_ms": round(sync_times_ms[len(sync_times_ms) // 2], 3),
                "p95_ms": round(sync_times_ms[int(len(sync_times_ms) * 0.95)], 3),
                "max_hz": round(1000.0 / (sum(sync_times_ms) / len(sync_times_ms)), 1),
            }
        else:
            report["sync_read_benchmark"] = {
                "supported": False,
                "success_count": 0,
            }
    finally:
        ph.closePort()

    out_path = pathlib.Path("/Users/arterialist/Projects/agi-research/paula-so100/results/stage1_bus_diagnostic.json")
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
