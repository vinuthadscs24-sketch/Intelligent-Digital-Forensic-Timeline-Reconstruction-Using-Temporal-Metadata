"""Convert a Windows EVTX log file to the project's forensic timeline CSV format."""

import argparse
import csv
from pathlib import Path
import xml.etree.ElementTree as ET


EVTX_NS = "{http://schemas.microsoft.com/win/2004/08/events/event}"


def _find_text(element, tag: str, default: str = "") -> str:
    node = element.find(f"{EVTX_NS}{tag}")
    return node.text.strip() if node is not None and node.text else default


def parse_evtx_records(evtx_path: Path) -> list[dict]:
    """Parse EVTX XML records (requires python-evtx) into project-schema row dicts."""
    try:
        import Evtx.Evtx as evtx  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "python-evtx is required to parse binary .evtx files. "
            "Install it with: pip install python-evtx"
        ) from exc

    rows = []
    with evtx.Evtx(str(evtx_path)) as log:
        for idx, record in enumerate(log.records(), start=1):
            root = ET.fromstring(record.xml())
            system = root.find(f"{EVTX_NS}System")
            event_data = root.find(f"{EVTX_NS}EventData")

            event_code = _find_text(system, "EventID", "") if system is not None else ""
            channel = _find_text(system, "Channel", "EventLog") if system is not None else "EventLog"
            computer = _find_text(system, "Computer", "") if system is not None else ""
            time_created_el = (
                system.find(f"{EVTX_NS}TimeCreated") if system is not None else None
            )
            system_time = (
                time_created_el.attrib.get("SystemTime", "")
                if time_created_el is not None
                else ""
            )

            data_map = {}
            if event_data is not None:
                for data_el in event_data.findall(f"{EVTX_NS}Data"):
                    name = data_el.attrib.get("Name", "")
                    if name and data_el.text:
                        data_map[name] = data_el.text.strip()

            target_file = data_map.get("TargetFilename", "")
            entity_key = target_file or computer
            if event_code == "2":
                prev_utc = data_map.get("PreviousCreationUtcTime", "")
                new_utc = data_map.get("NewCreationUtcTime", "")
                desc = f"{target_file or 'File'} creation time changed"
                notes = f"Sysmon Event ID 2 PreviousCreationUtcTime={prev_utc} NewCreationUtcTime={new_utc}"
            elif event_code == "11":
                desc = f"{target_file or 'File'} created"
                notes = f"Sysmon Event ID 11 ({channel})"
            elif event_code == "4616":
                desc = "The system time was changed"
                notes = f"Security Event ID 4616 ({channel})"
            elif event_code in {"1102", "104"}:
                desc = "The audit log was cleared"
                notes = f"Event ID {event_code} ({channel})"
            else:
                desc = f"Windows Event ID {event_code or 'unknown'}"
                notes = channel

            rows.append(
                {
                    "event_id": f"EVTX-{idx:04d}",
                    "source_type": "EventLog",
                    "event_description": desc,
                    "timestamp_original": system_time,
                    "timezone": "+00:00",
                    "entity_key": entity_key,
                    "notes": notes,
                }
            )
    return rows


def convert_evtx_to_csv(evtx_path: Path, output_csv: Path) -> int:
    """Parse EVTX XML records and write timeline CSV rows."""
    rows = parse_evtx_records(evtx_path)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "event_id",
        "source_type",
        "event_description",
        "timestamp_original",
        "timezone",
        "entity_key",
        "notes",
    ]
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return len(rows)


def main():
    parser = argparse.ArgumentParser(description="Convert .evtx log to timeline CSV.")
    parser.add_argument("evtx_path", type=Path, help="Path to input .evtx file.")
    parser.add_argument("output_csv", type=Path, help="Path to output CSV file.")
    args = parser.parse_args()

    count = convert_evtx_to_csv(args.evtx_path, args.output_csv)
    print(f"Wrote {count} events to {args.output_csv}")


if __name__ == "__main__":
    main()
