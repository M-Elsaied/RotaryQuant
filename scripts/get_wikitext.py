"""Download the WikiText-103 raw test split as one text file (standard library only).

    python scripts/get_wikitext.py wikitext103_test.txt
"""

import hashlib
import json
import sys
import time
import urllib.request

URL = (
    "https://datasets-server.huggingface.co/rows?dataset=Salesforce%2Fwikitext"
    "&config=wikitext-103-raw-v1&split=test&length=100&offset="
)
SHA256 = "bbf94c53a05abe9ee670d3b6343608095822c85e26de37c70b24fc571964574a"


def page(offset):
    for attempt in range(8):
        try:
            with urllib.request.urlopen(URL + str(offset), timeout=60) as f:
                return json.load(f)
        except OSError:
            time.sleep(5 * (attempt + 1))
    raise SystemExit(f"could not fetch rows from {offset}")


def main():
    first = page(0)
    rows = [r["row"]["text"] for r in first["rows"]]
    while len(rows) < first["num_rows_total"]:
        rows += [r["row"]["text"] for r in page(len(rows))["rows"]]
    data = "".join(rows).encode("utf-8")
    digest = hashlib.sha256(data).hexdigest()
    if digest != SHA256:
        raise SystemExit(f"unexpected content: sha256 {digest}")
    with open(sys.argv[1], "wb") as f:
        f.write(data)
    print(f"{len(rows)} rows, {len(data)} bytes -> {sys.argv[1]}")


if __name__ == "__main__":
    main()
