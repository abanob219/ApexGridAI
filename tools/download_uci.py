"""Explicit opt-in fetch of one Creative Commons dataset from its official archive."""
from pathlib import Path
import hashlib, urllib.request, zipfile, io, argparse
URL="https://archive.ics.uci.edu/static/public/851/steel%2Bindustry%2Benergy%2Bconsumption.zip"
ZIP_SHA="d82d28b33780ff1582507fcf08ae764ff648af459d58234370c551e62aadeaef"
CSV_SHA="9b1cee6f9cb9cd9df2b95814ca90a9a2ff15b7f5f1fba0fae3c643e82072eacc"
def sha(b):return hashlib.sha256(b).hexdigest()
if __name__=="__main__":
    p=argparse.ArgumentParser(description="Download the official CC BY 4.0 UCI Steel Industry Energy Consumption dataset.")
    p.add_argument("--out",default="local-data")
    a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    csv=out/"Steel_industry_data.csv"
    if csv.is_file():
        if sha(csv.read_bytes())!=CSV_SHA:raise SystemExit("Existing CSV checksum differs. Do not overwrite; choose another output directory.")
        print("Existing dataset verified:",csv);raise SystemExit(0)
    with urllib.request.urlopen(URL,timeout=30) as response:data=response.read(3_000_001)
    if len(data)>3_000_000 or sha(data)!=ZIP_SHA:raise SystemExit("Official dataset archive hash changed; verify source before use.")
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        if z.namelist()!=["Steel_industry_data.csv"]:raise SystemExit("Unexpected archive structure")
        info=z.getinfo("Steel_industry_data.csv")
        if info.file_size>4_000_000:raise SystemExit("Unexpected CSV size")
        content=z.read(info)
    if sha(content)!=CSV_SHA:raise SystemExit("CSV checksum mismatch")
    csv.write_bytes(content)
    print("Downloaded and verified 35,040-record UCI CC BY 4.0 dataset:",csv)
