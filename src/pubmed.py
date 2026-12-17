"""PubMed retrieval for a compound-disease pair, with a co-occurrence baseline.

A naive search for "drug AND disease" returns thousands of hits for any pair
of well-studied terms, and reporting that as evidence would repeat exactly
the popularity bias this project exists to measure. So the joint count is
compared against what independence would predict from each term's own
frequency, giving a lift ratio. Lift near 1 means the two terms co-occur no
more than chance; lift well above 1 means they are genuinely studied together.

E-utilities needs no API key below 3 requests/second. Be polite: this is a
public service.
"""
import os
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
TOOL = "repurposekg"
EMAIL = os.environ.get("NCBI_EMAIL", "")   # E-utilities asks for a contact
PAUSE = 0.4
TOTAL_PUBMED = 37_000_000   # order-of-magnitude denominator for lift


@dataclass
class Evidence:
    compound: str
    disease: str
    joint_hits: int = 0
    compound_hits: int = 0
    disease_hits: int = 0
    lift: float = 0.0
    abstracts: list = field(default_factory=list)
    error: str = ""

    @property
    def verdict(self) -> str:
        if self.error:
            return "lookup failed"
        if self.joint_hits == 0:
            return "no co-mentions found"
        if self.lift < 2:
            return "co-mentioned no more than chance"
        if self.joint_hits < 10:
            return f"sparse literature ({self.joint_hits} papers, lift {self.lift:.0f}x)"
        return f"studied together ({self.joint_hits} papers, lift {self.lift:.0f}x)"


def _get(endpoint: str, params: dict) -> str:
    params = {**params, "tool": TOOL, "email": EMAIL}
    url = f"{BASE}/{endpoint}?{urllib.parse.urlencode(params)}"
    with urllib.request.urlopen(url, timeout=20) as resp:
        return resp.read().decode("utf-8")


def _count(term: str) -> tuple[int, list]:
    xml = _get("esearch.fcgi", {"db": "pubmed", "term": term,
                                "retmax": 5, "retmode": "xml",
                                "sort": "relevance"})
    root = ET.fromstring(xml)
    count = int(root.findtext("Count", "0"))
    pmids = [e.text for e in root.findall(".//IdList/Id")]
    return count, pmids


def _abstracts(pmids: list) -> list:
    if not pmids:
        return []
    xml = _get("efetch.fcgi", {"db": "pubmed", "id": ",".join(pmids),
                               "retmode": "xml"})
    root = ET.fromstring(xml)
    out = []
    for art in root.findall(".//PubmedArticle"):
        pmid = art.findtext(".//PMID", "")
        title = art.findtext(".//ArticleTitle", "") or ""
        chunks = [e.text or "" for e in art.findall(".//Abstract/AbstractText")]
        year = art.findtext(".//PubDate/Year", "") or ""
        out.append({
            "pmid": pmid,
            "year": year,
            "title": title.strip(),
            "abstract": " ".join(chunks).strip(),
            "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
        })
    return out


def fetch_evidence(compound: str, disease: str, with_abstracts=True) -> Evidence:
    ev = Evidence(compound=compound, disease=disease)
    try:
        joint, pmids = _count(f'"{compound}"[tiab] AND "{disease}"[tiab]')
        time.sleep(PAUSE)
        c_hits, _ = _count(f'"{compound}"[tiab]')
        time.sleep(PAUSE)
        d_hits, _ = _count(f'"{disease}"[tiab]')
        time.sleep(PAUSE)

        ev.joint_hits = joint
        ev.compound_hits = c_hits
        ev.disease_hits = d_hits

        expected = (c_hits * d_hits) / TOTAL_PUBMED
        ev.lift = joint / expected if expected > 0 else 0.0

        if with_abstracts and pmids:
            ev.abstracts = _abstracts(pmids)
    except Exception as exc:
        ev.error = f"{type(exc).__name__}: {exc}"
    return ev


def main():
    cases = [
        ("Gemcitabine", "breast cancer"),       # plausible, real oncology drug
        ("Docetaxel", "breast cancer"),         # known treatment, should be high
        ("Fulvestrant", "breast cancer"),       # held-out positive
        ("Minoxidil", "breast cancer"),         # should be near chance
    ]
    print(f"{'pair':<40} {'joint':>7} {'lift':>8}  verdict")
    for compound, disease in cases:
        ev = fetch_evidence(compound, disease, with_abstracts=False)
        print(f"{compound + ' / ' + disease:<40} {ev.joint_hits:>7} "
              f"{ev.lift:>8.1f}  {ev.verdict}")

    print("\nsample abstracts for Fulvestrant / breast cancer:")
    ev = fetch_evidence("Fulvestrant", "breast cancer")
    for a in ev.abstracts[:2]:
        print(f"  [{a['year']}] {a['title'][:90]}")
        print(f"    {a['url']}")


if __name__ == "__main__":
    main()
