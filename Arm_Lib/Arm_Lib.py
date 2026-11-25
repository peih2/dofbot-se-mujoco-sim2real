#!/usr/bin/env python3
# coding: utf-8
"""Yahboom DOFBOT-SE serial driver (Windows COM / Linux /dev/ttyUSB compatible)."""

from time import sleep
import struct
import serial


class Arm_Device(object):
    def __init__(self, com="/dev/myserial"):
        self.addr = 0x15
        self.__HEAD = 0xFF
        self.__DEVICE_ID = 0xFC
        self.__COMPLEMENT = 257 - self.__DEVICE_ID
        self.FUNC_UART_SERVO = 0x0A
        self.servo_H = 0
        self.servo_L = 0
        self.id = 0
        self.ser = serial.Serial(com, 115200, timeout=0.25)
        sleep(0.45)
        self.ser.reset_input_buffer()

    def close(self):
        if getattr(self, "ser", None) is not None and self.ser.is_open:
            self.ser.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _read_byte(self):
        raw = self.ser.read(1)
        return raw[0] if raw else None

    def __receive_data(self):
        if self._read_byte() != self.__HEAD:
            return False
        if self._read_byte() != self.__DEVICE_ID - 1:
            return False
        ext_len = self._read_byte()
        ext_type = self._read_byte()
        if ext_len is None or ext_type is None or ext_len < 2:
            return False
        ext_data = []
        check_sum = ext_len + ext_type
        data_len = ext_len - 2
        rx_check_num = 0
        while len(ext_data) < data_len:
            value = self._read_byte()
            if value is None:
                return False
            ext_data.append(value)
            if len(ext_data) == data_len:
                rx_check_num = value
            else:
                check_sum += value
        if check_sum % 256 == rx_check_num:
            if ext_type == self.FUNC_UART_SERVO and len(ext_data) >= 3:
                self.servo_H = struct.unpack("B", bytearray(ext_data[0:1]))[0]
                self.servo_L = struct.unpack("B", bytearray(ext_data[1:2]))[0]
                self.id = struct.unpack("B", bytearray(ext_data[2:3]))[0]
            return True
        return False

    def Arm_serial_servo_write(self, id, angle, time):
        sleep(0.012)
        if id in (2, 3, 4):
            angle = 180 - angle
            pos = int((3100 - 900) * angle / 180 + 900)
        elif id == 5:
            pos = int((3700 - 380) * angle / 270 + 380)
        else:
            pos = int((3100 - 900) * angle / 180 + 900)
        cmd = [0xFF, 0xFC, 0x07, 0x10 + id, (pos >> 8) & 0xFF, pos & 0xFF, (time >> 8) & 0xFF, time & 0xFF]
        cmd.append(sum(cmd, 5) & 0xFF)
        self.ser.write(bytes(cmd))

    def Arm_serial_servo_write6(self, s1, s2, s3, s4, s5, s6, time):
        pos1 = int((3100 - 900) * s1 / 180 + 900)
        pos2 = int((3100 - 900) * (180 - s2) / 180 + 900)
        pos3 = int((3100 - 900) * (180 - s3) / 180 + 900)
        pos4 = int((3100 - 900) * (180 - s4) / 180 + 900)
        pos5 = int((3700 - 380) * s5 / 270 + 380)
        pos6 = int((3100 - 900) * s6 / 180 + 900)
        cmd = [
            0xFF, 0xFC, 0x11, 0x1D,
            (pos1 >> 8) & 0xFF, pos1 & 0xFF,
            (pos2 >> 8) & 0xFF, pos2 & 0xFF,
            (pos3 >> 8) & 0xFF, pos3 & 0xFF,
            (pos4 >> 8) & 0xFF, pos4 & 0xFF,
            (pos5 >> 8) & 0xFF, pos5 & 0xFF,
            (pos6 >> 8) & 0xFF, pos6 & 0xFF,
            (time >> 8) & 0xFF, time & 0xFF,
        ]
        cmd.append(sum(cmd, 5) & 0xFF)
        self.ser.write(bytes(cmd))

    def Arm_serial_servo_read(self, id):
        self.ser.reset_input_buffer()
        cmd = [0xFF, 0xFC, 0x03, id + 0x30]
        cmd.append(sum(cmd, 5) & 0xFF)
        packet = bytes(cmd)
        self.ser.write(packet)
        sleep(0.025)
        self.__receive_data()
        self.ser.reset_input_buffer()
        d = 0
        for _ in range(4):
            self.id = 0
            self.ser.write(packet)
            sleep(0.025)
            if self.__receive_data() and self.id == (id + 0x30):
                val = self.servo_H * 256 + self.servo_L
                if val > 0:
                    d = val
                    break
        if d < 50 or d > 4095:
            return None
        if id == 5:
            d = max(0, min(270, int(270 * (d - 380) / (3700 - 380))))
        else:
            d = max(0, min(180, int(180 * (d - 900) / (3100 - 900))))
        if id in (2, 3, 4):
            d = 180 - d
        return d

    def Arm_serial_set_torque(self, onoff):
        flag = 0x01 if onoff == 1 else 0x00
        cmd = [0xFF, 0xFC, 0x04, 0x1A, flag]
        cmd.append(sum(cmd, 5) & 0xFF)
        self.ser.write(bytes(cmd))
        sleep(0.01)

    def Arm_RGB_set(self, red, green, blue):
        cmd = [self.__HEAD, self.__DEVICE_ID, 0x06, 0x02, red & 0xFF, green & 0xFF, blue & 0xFF]
        cmd.append(sum(cmd, self.__COMPLEMENT) & 0xFF)
        self.ser.write(bytes(cmd))

    def Arm_Buzzer_On(self, delay=0xFF):
        if delay != 0:
            cmd = [0xFF, 0xFC, 0x04, 0x06, delay & 0xFF]
            cmd.append(sum(cmd, 5) & 0xFF)
            self.ser.write(bytes(cmd))
