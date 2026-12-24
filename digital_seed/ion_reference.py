"""Reproduce descriptive summaries of verified Wilbers et al. processed workbooks.

No third-party code execution, no calibration, no biological validation.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics
import xml.etree.ElementTree as ET
import zipfile

NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
SOURCE = {
    "data_fig1.xlsx": (2543679, "1dcc78336acaba23dffe5db8631006bebee71234"),
    "Na_data_fig2.xlsx": (548562, "cd702d7f1ca65b0b88a2565f289740546902e36b"),
    "K_data_fig2.xlsx": (302011, "287720f8db3b20b167edd9e639dd67b0a1194def"),
    "data_fig3.xlsx": (179094, "2cb734a19306dadbb3db051d3a55b18b08c86639"),
    "data_fig4.xlsx": (108029, "30ba48520d8d27a7f4db8aaa6abc7ae0f80ba7d3"),
}

def verified_rows(path):
    expected_size, expected_sha = SOURCE[path.name]
    payload = path.read_bytes()
    if len(payload) != expected_size or hashlib.sha1(payload).hexdigest() != expected_sha:
        raise ValueError(f"Archive checksum mismatch: {path.name}")
    with zipfile.ZipFile(path) as z:
        book = ET.fromstring(z.read("xl/workbook.xml"))
        if book.find("m:sheets/m:sheet", NS).attrib["name"] != "data":
            raise ValueError("Unexpected workbook schema")
        strings = ["".join(x.itertext()) for x in
                   ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", NS)]
        table = []
        for node in ET.fromstring(z.read("xl/worksheets/sheet1.xml")).findall("m:sheetData/m:row", NS):
            row = {}
            for cell in node.findall("m:c", NS):
                col = "".join(c for c in cell.attrib["r"] if c.isalpha())
                v = cell.find("m:v", NS)
                value = v.text if v is not None else ""
                row[col] = strings[int(value)] if cell.attrib.get("t") == "s" and value else value
            table.append(row)
    head = table[0]
    names = {key: value.replace(" ", "") for key, value in head.items()}
    if len(set(names.values())) != len(names):
        raise ValueError("Ambiguous normalized headings")
    return [{names[k]: v for k, v in row.items() if k in names} for row in table[1:]]

def number(value):
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None

def summary(values):
    values = [v for v in values if v is not None]
    return {"n": len(values), "mean": statistics.mean(values) if values else None,
            "sd": statistics.stdev(values) if len(values)>1 else None}

def ap_summary(rows):
    groups = defaultdict(list)
    unique = set()
    for r in rows:
        if r.get("species(H=human,M=mouse)") != "H":
            continue
        frequency = number(r.get("frequencyofstimulation,Hz"))
        cell = r.get("filename")
        if not cell or frequency is None:
            raise ValueError("Missing human recording ID/frequency")
        if (cell, frequency) in unique:
            raise ValueError("Duplicate recording/frequency")
        unique.add((cell, frequency))
        first = number(r.get("upstroke_1(mV/ms)"))
        last = number(r.get("upstroke_20"))
        groups[frequency].append((first, 100*last/first if first and last is not None else None))
    return {"recording_ids": len({a for a,_ in unique}),
            "frequencies": [{"frequency_hz": f, "first_upstroke_mv_ms": summary(a for a,_ in g),
                             "ap20_to_ap1_pct": summary(b for _,b in g)} for f,g in sorted(groups.items())]}

def na_summary(rows):
    groups = defaultdict(list)
    seen = set()
    for r in rows:
        name = r.get("Filename", "")
        if not name:
            continue
        if name in seen or name[0] not in "HM":
            raise ValueError("Unexpected or duplicate recording")
        seen.add(name)
        groups[name[0]].append(r)
    return {s: {"recordings": len(g), "relative_current": {
                   str(n): summary(number(r.get(f"relative_amp_Hnarrow_{n}")) for r in g)
                   for n in (1,2,20,50,100,200)}} for s,g in sorted(groups.items())}

def k_summary(rows):
    return {s: {"recordings": sum(r.get("species")==s for r in rows),
                "relative_current": {str(n): summary(number(r.get(f"amp_h_n_{n}"))
                    for r in rows if r.get("species")==s) for n in (1,2,20,50,100,200)}}
            for s in ("H","M")}

def kinetics_summary(rows, kind):
    # Figure 3 workbook has no source-script exclude column, so these are
    # explicitly unfiltered descriptive statistics rather than reproduced QC.
    def species(r):
        return r.get("Filename","")[:1] if kind=="Na" else r.get("Species","")[:1]
    return {s: {key: summary(number(r.get(key)) for r in rows if species(r)==s)
                for key in ("Vhalf_act","Vhalf_inact")} for s in ("H","M")}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    report = {"source": "10.34894/L5J0SD v3.0", "status":"processed_reference_only",
              "ap":ap_summary(verified_rows(args.directory/"data_fig1.xlsx")),
              "sodium":na_summary(verified_rows(args.directory/"Na_data_fig2.xlsx")),
              "potassium":k_summary(verified_rows(args.directory/"K_data_fig2.xlsx")),
              "kinetics_unfiltered": {k:kinetics_summary(verified_rows(args.directory/f),k) for k,f in (("Na","data_fig3.xlsx"),("K","data_fig4.xlsx"))}}
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")

if __name__ == "__main__":
    main()
