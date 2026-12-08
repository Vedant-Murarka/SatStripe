import argparse
import csv
from datetime import date
from getpass import getpass
from html.parser import HTMLParser
from http.cookiejar import CookieJar
from pathlib import Path
import re
import sys
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, build_opener, HTTPCookieProcessor


API_URL = "https://ladsweb.modaps.eosdis.nasa.gov/api/v2/content/archives"
ARCHIVE_URL = "https://ladsweb.modaps.eosdis.nasa.gov/archive"
FILE_PATTERN = re.compile(r"MOD021KM\.A(\d{7})\.\d{4}\.061\.\d+\.hdf")


class FileLinkParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            href = dict(attrs).get("href", "")
            match = FILE_PATTERN.search(href)
            if match:
                self.links.append((match.group(0), match.group(1)))


class LAADSClient:
    def __init__(self, token):
        self.token = token
        self.opener = build_opener(HTTPCookieProcessor(CookieJar()))

    def read(self, url, timeout=90):
        request = Request(
            url,
            headers={
                "Authorization": f"Bearer {self.token}",
                "X-Requested-With": "XMLHttpRequest",
                "User-Agent": "satellite-destriping-student-project/1.0",
            },
        )
        with self.opener.open(request, timeout=timeout) as response:
            return response.read()

    def check_access(self):
        self.read(f"{ARCHIVE_URL}/README")


def find_scene(day, region, client):
    query = urlencode(
        {
            "products": "MOD021KM",
            "collections": "61",
            "temporalRanges": f"{day.isoformat()}..{day.isoformat()}",
            "regions": region,
        }
    )
    page = client.read(f"{API_URL}?{query}").decode("utf-8", errors="replace")
    parser = FileLinkParser()
    parser.feed(page)
    matches = sorted(set(parser.links))
    if not matches:
        raise RuntimeError(f"No Terra MOD021KM granule found for {day} in region {region}.")
    filename, year_day = matches[0]
    year, doy = year_day[:4], year_day[4:]
    return filename, f"allData/61/MOD021KM/{year}/{doy}/{filename}"


def download_file(relative_path, output_path, client):
    url = f"{ARCHIVE_URL}/{relative_path}"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = output_path.with_suffix(output_path.suffix + ".part")
    try:
        request = Request(
            url,
            headers={"Authorization": f"Bearer {client.token}", "X-Requested-With": "XMLHttpRequest"},
        )
        with client.opener.open(request, timeout=180) as response, partial_path.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
        partial_path.replace(output_path)
    except Exception:
        partial_path.unlink(missing_ok=True)
        raise
    return url


def main():
    parser = argparse.ArgumentParser(
        description="Find and download Terra MODIS MOD021KM scenes containing band 30."
    )
    parser.add_argument(
        "--dates",
        nargs="+",
        default=["2018-06-15", "2021-06-15", "2024-06-15"],
        help="Acquisition dates (YYYY-MM-DD); defaults span three years.",
    )
    parser.add_argument(
        "--region",
        default="[BBOX]E68 N36 E90 S8",
        help="LAADS region filter; default is a broad India bounding box.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "raw" / "modis_scenes",
    )
    parser.add_argument(
        "--known-issue-example",
        action="store_true",
        help="Also download NASA's documented Terra band-30 striped granule from Collection 6.",
    )
    args = parser.parse_args()
    try:
        dates = [date.fromisoformat(value) for value in args.dates]
    except ValueError as exc:
        parser.error(f"Dates must use YYYY-MM-DD format: {exc}")
    if any(day < date(2014, 6, 1) for day in dates):
        parser.error("Use dates after 2014-06-01 to target Terra band 30 detector striping.")

    token = getpass("Paste your Earthdata token (input hidden): ").strip()
    if not token:
        parser.error("An Earthdata token is required.")
    client = LAADSClient(token)
    try:
        client.check_access()
    except HTTPError as exc:
        if exc.code == 401:
            print(
                "LAADS rejected the token. Generate a fresh Earthdata token and confirm that "
                "'LAADS Web' and 'LAADS DAAC Cumulus (PROD)' are approved under "
                "Earthdata Login > Applications > Authorized Apps.",
                file=sys.stderr,
            )
            return 1
        raise
    except URLError as exc:
        print(f"Could not connect to LAADS: {exc}", file=sys.stderr)
        return 1

    manifest_path = args.output_dir / "manifest.csv"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with manifest_path.open("w", newline="", encoding="utf-8") as manifest_file:
            writer = csv.DictWriter(manifest_file, fieldnames=["date", "filename", "url", "local_path"])
            writer.writeheader()
            for day in dates:
                try:
                    filename, relative_path = find_scene(day, args.region, client)
                    output_path = args.output_dir / filename
                    if output_path.exists() and output_path.stat().st_size > 0:
                        url = f"{ARCHIVE_URL}/{relative_path}"
                        print(f"Already downloaded: {filename}")
                    else:
                        print(f"Downloading {filename} ...")
                        url = download_file(relative_path, output_path, client)
                    writer.writerow(
                        {"date": day.isoformat(), "filename": filename, "url": url, "local_path": str(output_path)}
                    )
                    manifest_file.flush()
                    print(f"Saved {output_path}")
                except (HTTPError, URLError, TimeoutError, RuntimeError) as exc:
                    print(f"Could not retrieve {day}: {exc}", file=sys.stderr)
                    return 1
            if args.known_issue_example:
                filename = "MOD021KM.A2014151.1710.006.2014225015652.hdf"
                relative_path = f"allData/6/MOD021KM/2014/151/{filename}"
                output_path = args.output_dir / filename
                try:
                    if output_path.exists() and output_path.stat().st_size > 0:
                        url = f"{ARCHIVE_URL}/{relative_path}"
                        print(f"Already downloaded: {filename}")
                    else:
                        print(f"Downloading NASA known-issue example {filename} ...")
                        url = download_file(relative_path, output_path, client)
                    writer.writerow(
                        {"date": "2014-151", "filename": filename, "url": url, "local_path": str(output_path)}
                    )
                    print(f"Saved {output_path}")
                except (HTTPError, URLError, TimeoutError) as exc:
                    print(f"Could not retrieve NASA's known-issue example: {exc}", file=sys.stderr)
                    return 1
    except HTTPError as exc:
        print(f"LAADS rejected the request ({exc.code}). Check your token and try again.", file=sys.stderr)
        return 1

    print(f"Manifest saved to {manifest_path}")
    print("These are raw Level-1B granules; band extraction and scene inspection are the next steps.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
