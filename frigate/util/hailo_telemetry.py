"""Read supported chip telemetry inside the process owning the shared VDevice."""

import math


def finite_number(value):
    """Return a finite numeric sensor value, never a fabricated zero."""
    value = float(value)
    return round(value, 2) if math.isfinite(value) else None


def read_device_telemetry(devices) -> list[dict]:
    """Read temperature and core-rail power without resetting or reconfiguring chips."""
    result = []
    for index, device in enumerate(devices):
        row = {"id": str(getattr(device, "device_id", index)), "errors": {}}
        try:
            info = device.control.identify()
            row["board"] = str(getattr(info, "board_name", "Hailo"))
            row["firmware"] = str(getattr(info, "firmware_version", ""))
            row["architecture"] = str(getattr(info, "device_architecture", "HAILO8"))
        except Exception as error:  # noqa: BLE001 - unsupported telemetry must not stop inference
            row["errors"]["identity"] = type(error).__name__
        try:
            temperature = device.control.get_chip_temperature()
            row["temperature"] = finite_number(temperature.ts0_temperature)
            row["temperature_ts1"] = finite_number(temperature.ts1_temperature)
        except Exception as error:  # noqa: BLE001
            row["errors"]["temperature"] = type(error).__name__
        try:
            from hailo_platform import DvmTypes, PowerMeasurementTypes

            # Explicit core rail, not AUTO's M.2 overcurrent-protection source.
            row["core_power_w"] = finite_number(
                device.control.power_measurement(
                    DvmTypes.VDD_CORE, PowerMeasurementTypes.POWER
                )
            )
        except Exception as error:  # noqa: BLE001
            row["errors"]["core_power"] = type(error).__name__
        result.append(row)
    return result
