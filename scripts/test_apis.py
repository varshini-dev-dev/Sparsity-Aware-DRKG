# scripts/test_apis.py
import urllib.request
import urllib.parse
import json

drug = "Metformin"
disease = "Diabetes Mellitus"
q_pub = f"({drug}) AND ({disease})"
url_pub = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pubmed&retmode=json&term={urllib.parse.quote(q_pub)}"

print("Querying PubMed...")
try:
    req = urllib.request.Request(url_pub, headers={"User-Agent": "DRKG-Repurposing-Dashboard/1.0"})
    with urllib.request.urlopen(req, timeout=5) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        count = int(data.get("esearchresult", {}).get("count", 0))
        print("PubMed count:", count)
except Exception as e:
    print("PubMed error:", e)

term_ct = f"{drug} {disease}"
url_ct = f"https://clinicaltrials.gov/api/v2/studies?query.term={urllib.parse.quote(term_ct)}&pageSize=1"
print("Querying ClinicalTrials.gov...")
try:
    req = urllib.request.Request(url_ct, headers={"User-Agent": "DRKG-Repurposing-Dashboard/1.0"})
    with urllib.request.urlopen(req, timeout=5) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        count_ct = data.get("totalCount", 0)
        print("ClinicalTrials count:", count_ct)
except Exception as e:
    print("ClinicalTrials error:", e)
