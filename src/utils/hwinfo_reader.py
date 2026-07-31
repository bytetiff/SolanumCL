
import ctypes
import sys

HWiNFO_SM_NAME      = "Global\\HWiNFO_SENS_SM2"
HWiNFO_SIGNATURE    = 0x4F464E49  # 'INFO'

SENSOR_NAME_LEN  = 128
READING_LABEL_LEN = 128
UNIT_LEN          = 16


class SMMHeader(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("dwSignature",              ctypes.c_uint32),
        ("dwVersion",                ctypes.c_uint32),
        ("dwRevision",               ctypes.c_uint32),
        ("poll_time",                ctypes.c_int64),
        ("dwOffsetOfSensorSection",  ctypes.c_uint32),
        ("dwSizeOfSensorElement",    ctypes.c_uint32),
        ("dwNumSensorElements",      ctypes.c_uint32),
        ("dwOffsetOfReadingSection", ctypes.c_uint32),
        ("dwSizeOfReadingElement",   ctypes.c_uint32),
        ("dwNumReadingElements",     ctypes.c_uint32),
    ]


class SensorElement(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("dwSensorID",       ctypes.c_uint32),
        ("dwSensorInst",     ctypes.c_uint32),
        ("szSensorNameOrig", ctypes.c_char * SENSOR_NAME_LEN),
        ("szSensorNameUser", ctypes.c_char * SENSOR_NAME_LEN),
    ]


class ReadingElement(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("tReading",      ctypes.c_uint32),
        ("dwSensorIndex", ctypes.c_uint32),
        ("dwReadingID",   ctypes.c_uint32),
        ("szLabelOrig",   ctypes.c_char * READING_LABEL_LEN),
        ("szLabelUser",   ctypes.c_char * READING_LABEL_LEN),
        ("szUnit",        ctypes.c_char * UNIT_LEN),
        ("Value",         ctypes.c_double),
        ("ValueMin",      ctypes.c_double),
        ("ValueMax",      ctypes.c_double),
        ("ValueAvg",      ctypes.c_double),
    ]

READING_TYPES = {0: "None", 1: "Temp", 2: "Volt", 3: "Fan", 4: "Current",
                 5: "Power", 6: "Clock", 7: "Usage", 8: "Other"}


class HWiNFOReader:
    def __init__(self):
        k32 = ctypes.windll.kernel32
        FILE_MAP_READ = 0x0004

        k32.OpenFileMappingW.restype  = ctypes.c_void_p
        k32.MapViewOfFile.restype     = ctypes.c_void_p
        k32.UnmapViewOfFile.argtypes  = [ctypes.c_void_p]
        k32.CloseHandle.argtypes      = [ctypes.c_void_p]

        handle = k32.OpenFileMappingW(FILE_MAP_READ, False, HWiNFO_SM_NAME)
        if not handle:
            raise RuntimeError(
                "Не удалось открыть HWiNFO Shared Memory.\n"
                "Убедитесь, что HWiNFO64 запущен и включена "
                "'Поддержка совместно используемой памяти'."
            )

        ptr = k32.MapViewOfFile(handle, FILE_MAP_READ, 0, 0, ctypes.sizeof(SMMHeader))
        if not ptr:
            k32.CloseHandle(handle)
            raise RuntimeError("MapViewOfFile (header) failed")

        hdr = SMMHeader.from_buffer_copy(ctypes.string_at(ptr, ctypes.sizeof(SMMHeader)))
        total_size = max(
            hdr.dwOffsetOfReadingSection + hdr.dwSizeOfReadingElement * hdr.dwNumReadingElements,
            hdr.dwOffsetOfSensorSection  + hdr.dwSizeOfSensorElement  * hdr.dwNumSensorElements,
        ) + 4096
        k32.UnmapViewOfFile(ptr)

        ptr_full = k32.MapViewOfFile(handle, FILE_MAP_READ, 0, 0, total_size)
        if not ptr_full:
            k32.CloseHandle(handle)
            raise RuntimeError("MapViewOfFile (full) failed")

        self._handle  = handle
        self._ptr     = ptr_full
        self._size    = total_size
        self._k32     = k32
        self._total_size = total_size
        self._refresh()

    def _refresh(self):
        self._raw = ctypes.string_at(self._ptr, self._total_size)

    def _read_header(self) -> SMMHeader:
        return SMMHeader.from_buffer_copy(self._raw)

    def read_sensors(self, refresh: bool = True) -> list:
        if refresh:
            self._refresh()
        hdr = self._read_header()

        sensors = []
        for i in range(hdr.dwNumSensorElements):
            offset = hdr.dwOffsetOfSensorSection + i * hdr.dwSizeOfSensorElement
            data = self._raw[offset: offset + ctypes.sizeof(SensorElement)]
            s = SensorElement.from_buffer_copy(data)
            sensors.append(s.szSensorNameUser.decode("utf-8", errors="replace").strip("\x00"))

        results = []
        for i in range(hdr.dwNumReadingElements):
            offset = hdr.dwOffsetOfReadingSection + i * hdr.dwSizeOfReadingElement
            data = self._raw[offset: offset + ctypes.sizeof(ReadingElement)]
            r = ReadingElement.from_buffer_copy(data)

            sensor_name = sensors[r.dwSensorIndex] if r.dwSensorIndex < len(sensors) else "?"
            label = r.szLabelUser.decode("utf-8", errors="replace").strip("\x00")
            unit  = r.szUnit.decode("utf-8", errors="replace").strip("\x00")
            rtype = READING_TYPES.get(r.tReading, "?")

            results.append({
                "sensor": sensor_name,
                "label":  label,
                "type":   rtype,
                "unit":   unit,
                "value":  r.Value,
            })

        return results

    def get_gpu_power_w(self) -> float:
        tbp = -1.0
        tgp = -1.0
        for s in self.read_sensors(refresh=False):
            if s["type"] != "Power":
                continue
            sensor = s["sensor"]
            label  = s["label"]
            if "Arc" not in sensor and "GPU" not in sensor:
                continue
            if "TBP" in label or "плат" in label:
                tbp = s["value"]
            elif "TGP" in label or "ГП" in label:
                tgp = s["value"]
        return tbp if tbp >= 0 else tgp

    def close(self):
        self._k32.UnmapViewOfFile(self._ptr)
        self._k32.CloseHandle(self._handle)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


if __name__ == "__main__":
    show_all = "--all" in sys.argv

    with HWiNFOReader() as reader:
        sensors = reader.read_sensors()

    print(f"Всего показаний: {len(sensors)}\n")

    for s in sensors:
        if show_all or "GPU" in s["sensor"] or "GPU" in s["label"] or "Arc" in s["sensor"]:
            print(f"[{s['type']:6}] {s['sensor']} / {s['label']}: "
                  f"{s['value']:.2f} {s['unit']}")
