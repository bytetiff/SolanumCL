
import threading
import time
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class EnergyResult:
    duration_s:   float
    samples:      int
    mean_power_w: float
    max_power_w:  float
    energy_wh:    float
    energy_j:     float
    co2_g:        float

    def __str__(self):
        return (
            f"Duration:    {self.duration_s:.1f} s\n"
            f"Samples:     {self.samples}\n"
            f"Mean power:  {self.mean_power_w:.1f} W\n"
            f"Peak power:  {self.max_power_w:.1f} W\n"
            f"Energy:      {self.energy_j:.0f} J  ({self.energy_wh*1000:.1f} mWh)\n"
            f"CO2 equiv.:  {self.co2_g:.2f} g"
        )


class EnergyMeter:

    def __init__(self, interval: float = 1.0, co2_factor: float = 0.332):
        self.interval   = interval
        self.co2_factor = co2_factor
        self._reader    = None
        self._thread:   Optional[threading.Thread] = None
        self._stop_evt  = threading.Event()
        self._samples:  List[float] = []
        self._t_start:  float = 0.0
        self._t_end:    float = 0.0
        self._running   = False

    def _poll(self):
        while not self._stop_evt.wait(self.interval):
            try:
                self._reader._refresh()
                w = self._reader.get_gpu_power_w()
                if w >= 0:
                    self._samples.append(w)
            except Exception:
                pass

    def start(self):
        try:
            import sys
            from pathlib import Path
            _root = str(Path(__file__).resolve().parent.parent.parent)
            if _root not in sys.path:
                sys.path.insert(0, _root)
            from src.utils.hwinfo_reader import HWiNFOReader
            self._reader = HWiNFOReader()
        except Exception as e:
            print(f"[EnergyMeter] HWiNFO недоступен: {e}")
            self._reader = None

        self._samples.clear()
        self._stop_evt.clear()
        self._t_start = time.perf_counter()
        self._running = True

        if self._reader:
            self._thread = threading.Thread(target=self._poll, daemon=True)
            self._thread.start()

    def stop(self) -> EnergyResult:
        self._t_end = time.perf_counter()
        self._stop_evt.set()
        if self._thread:
            self._thread.join(timeout=self.interval + 1)
        if self._reader:
            self._reader.close()
        self._running = False
        return self._compute()

    def _compute(self) -> EnergyResult:
        duration = self._t_end - self._t_start
        if not self._samples:
            return EnergyResult(duration, 0, 0.0, 0.0, 0.0, 0.0, 0.0)

        mean_w  = sum(self._samples) / len(self._samples)
        max_w   = max(self._samples)
        energy_j  = mean_w * duration
        energy_wh = energy_j / 3600
        co2_g     = energy_wh / 1000 * self.co2_factor * 1000

        return EnergyResult(
            duration_s=round(duration, 2),
            samples=len(self._samples),
            mean_power_w=round(mean_w, 2),
            max_power_w=round(max_w, 2),
            energy_wh=round(energy_wh, 6),
            energy_j=round(energy_j, 2),
            co2_g=round(co2_g, 4),
        )

    def summary(self) -> str:
        return str(self._compute())

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *_):
        self.result = self.stop()
        print("\n[EnergyMeter]")
        print(self.result)


if __name__ == "__main__":
    print("Тест EnergyMeter — 5 секунд замера...")
    with EnergyMeter(interval=0.5) as em:
        time.sleep(5)
    print("\nГотово.")
