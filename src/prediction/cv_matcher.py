"""Extract CV text and rank scholarship listings using weighted term overlap."""

from collections import Counter
import csv
from datetime import date, datetime
from io import BytesIO
import math
from pathlib import Path
import re
import subprocess
from urllib.parse import urlsplit
import xml.etree.ElementTree as ET
from zipfile import BadZipFile, ZipFile

WORD = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
STOP_WORDS = set("""
a an and are as at be by can degree for from has have i in is it my of on or
our scholarship scholarships student students that the their this to was were
will with your education university program programme experience work skills
""".split())
PROVIDER_HOSTS = {
    "scholarships.gov.in", "www.cbse.gov.in", "oasis.gov.in", "svmcm.wb.gov.in",
    "www.sbiashascholarship.co.in", "www.sitaramjindalfoundation.org",
    "scholarships.reliancefoundation.org", "wbmdfcscholarship.in",
}
DATE_FORMATS = ("%d %B %Y", "%d %b %Y", "%d-%m-%Y", "%Y-%m-%d", "%d/%m/%Y")


def extract_cv(data, suffix):
    try:
        if suffix == ".txt":
            text = data.decode("utf-8-sig")
        elif suffix == ".docx":
            with ZipFile(BytesIO(data)) as archive:
                entry = archive.getinfo("word/document.xml")
                if entry.file_size > 10_000_000:
                    raise ValueError("The DOCX document is too large.")
                root = ET.fromstring(archive.read(entry))
                text = "\n".join(
                    "".join(node.text or "" for node in p.iter(WORD + "t"))
                    for p in root.iter(WORD + "p")
                )
        elif suffix == ".pdf":
            try:
                result = subprocess.run(
                    ["pdftotext", "-layout", "-", "-"], input=data, capture_output=True,
                    check=True, timeout=12,
                )
            except FileNotFoundError:
                raise ValueError("PDF upload requires Poppler's pdftotext. Use a DOCX or TXT file.") from None
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                raise ValueError("Could not read this PDF. Try a text-based PDF, DOCX, or TXT file.") from None
            text = result.stdout.decode("utf-8")
        else:
            raise ValueError("Upload a PDF, DOCX, or UTF-8 TXT file.")
    except (BadZipFile, ET.ParseError, KeyError, UnicodeError):
        raise ValueError("The file could not be read. Check that it is a valid PDF, DOCX, or UTF-8 TXT.") from None

    if not text.strip() or "\x00" in text:
        raise ValueError("No readable CV text found. For a scanned PDF, export the text first or use DOCX or TXT.")
    return text[:80_000]


def terms(text):
    words = re.findall(r"[^\W\d_]+", text.casefold())
    return {word for word in words if len(word) > 2 and word not in STOP_WORDS}


def expired(deadline, today):
    for pattern in DATE_FORMATS:
        try:
            return datetime.strptime(deadline, pattern).date() < today
        except ValueError:
            continue
    return False


def listing_link(url):
    try:
        parsed = urlsplit(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username:
            return "", ""
        kind = "Provider / government site" if parsed.hostname in PROVIDER_HOSTS else "Listing source"
        return url, kind
    except ValueError:
        return "", ""


class ScholarshipMatcher:
    def __init__(self, path):
        with Path(path).open(encoding="utf-8", newline="") as handle:
            rows = [
                row for row in csv.DictReader(handle)
                if row["category"] not in {"Education Loan", "Internship"}
            ]
        self.listings = []
        frequencies = Counter()
        for row in rows:
            title_terms = terms(row["title"])
            detail_terms = terms(" ".join(row[key] for key in ("eligibility", "location")))
            frequencies.update(title_terms | detail_terms)
            self.listings.append((row, title_terms, detail_terms))
        self.weights = {
            word: 1 + math.log((1 + len(rows)) / (1 + count))
            for word, count in frequencies.items()
        }

    def match(self, cv, limit=10, today=None):
        query = terms(cv)
        today = today or date.today()
        ranked = []
        for row, title_terms, detail_terms in self.listings:
            shared = query & (title_terms | detail_terms)
            if not shared:
                continue
            weight = sum(self.weights[word] * (2 if word in title_terms else 1) for word in sorted(shared))
            score = weight / math.sqrt(max(1, len(title_terms | detail_terms)))
            past = expired(row["deadline"], today)
            url, link_kind = listing_link(row["url"])
            result = {key: row[key] for key in ("title", "award", "eligibility", "deadline", "location", "category")}
            result.update(
                url=url, link_kind=link_kind, past_deadline=past,
                matched_terms=sorted(shared, key=lambda word: (-self.weights[word], word))[:6],
            )
            is_provider = link_kind == "Provider / government site"
            ranked.append((score * (0.45 if past else 1), is_provider, bool(url), result))
        ranked.sort(key=lambda item: item[:3], reverse=True)

        matches, seen = [], set()
        for _, _, _, result in ranked:
            title = " ".join(result["title"].casefold().split())
            if title in seen:
                continue
            seen.add(title)
            matches.append(result)
            if len(matches) == limit:
                break
        return matches
