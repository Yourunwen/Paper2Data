# Paper2Data & UrbanDataMiner

[![Website](https://img.shields.io/badge/Website-UrbanDataMiner-blue)](https://urbandataminer.github.io/)
[![Paper](https://img.shields.io/badge/Paper-KDD%202027-green)](https://doi.org/10.1145/3862868.3871668)

**Paper2Data: Large-Scale LLM Extraction and Metadata Structuring of Urban Data from Scientific Literature**

Runwen You, Tong Xia, Jingzhi Wang, Jiankun Zhang, Tengyao Tu, Jinghua Piao, Yi Chang, and Yong Li

Accepted at **KDD 2027** (AI for Sciences, Volume 1). [DOI 10.1145/3862868.3871668](https://doi.org/10.1145/3862868.3871668) · [BibTeX](#citation)

Paper2Data uses large language models to identify datasets in scientific papers and extract structured metadata. In our study, we extracted **65,632 urban dataset records** from **15,726 Nature-affiliated articles** published between 2016 and 2025. [Search UrbanDataMiner](https://urbandataminer.github.io/) to find records by topic, location, or time period.

The PDF in this repository is an earlier manuscript. Please use the citation below for the accepted paper. The DOI link will become active when ACM publishes the proceedings.

## Search the UrbanDataMiner API

The search service uses a temporary address. Copy the current `apiBase` value from the [portal configuration](https://github.com/Urbandataminer/Urbandataminer.github.io/blob/main/public/api-config.js) into the command below. Use the base URL without a trailing slash.

```bash
export URBANDATAMINER_API_BASE="REPLACE_WITH_CURRENT_API_BASE"
```

Both examples request the five most relevant records for a query. If the address changes, update the environment variable before retrying.

### curl

```bash
curl -X POST "$URBANDATAMINER_API_BASE/search" \
  -H 'Content-Type: application/json' \
  -d '{
    "query": "air quality monitoring data in New York City",
    "top_k": 5
  }'
```

### Python

```python
import os

import requests


def search_urban_data(query, top_k=5):
    base_url = os.environ["URBANDATAMINER_API_BASE"].rstrip("/")
    response = requests.post(
        f"{base_url}/search",
        json={"query": query, "top_k": top_k},
        timeout=60,
    )
    response.raise_for_status()
    return response.json()


if __name__ == "__main__":
    results = search_urban_data("air quality monitoring data in New York City")
    for i, item in enumerate(results, 1):
        data = item.get("data", {})
        print(f"[{i}] Title: {data.get('Data_Name')}")
        print(f"    Source: {data.get('URL')}\n")
```

## Run Paper2Data locally

### 1. Requirements
From the repository root, choose one of the following installation methods.
```bash
# Using conda (recommended if you have complex dependencies)
conda env create -f environment.yml
conda activate data

# OR using pip
pip install -r requirements.txt
```

### 2. Running the Extractor
Replace the placeholders with your model endpoint, model name, and API key to extract records from the sample articles.
```bash
python src/extractor.py \
    --articles-dir "./data/Nature" \
    --base-url "YOUR_API_BASE" \
    --model-name "YOUR_MODEL_NAME" \
    --api-key "YOUR_API_KEY" \
    --threads 4
```

---

## System architecture

![Paper2Data workflow from literature curation to portal construction](framework.png)

The Paper2Data pipeline consists of six automated steps:
1. **Literature Curation:** Constructing a large-scale corpus of publications.
2. **Schema-guided Metadata Extraction:** Transforming unstructured mentions into structured records using LLMs.
3. **Evidence-aware Data Verification:** Grounding extracted metadata in the original text to mitigate hallucination.
4. **Metadata Refinement and Harmonization:** Standardizing temporal, geographic, and categorical fields.
5. **External Resource Linking:** Retrieving and verifying accessible URLs via a web search API.
6. **Data Portal Construction:** Indexing verified data cards into the UrbanDataMiner portal.

---

## Citation

```bibtex
@inproceedings{you2027paper2data,
  author = {You, Runwen and
          Xia, Tong and
          Wang, Jingzhi and
          Zhang, Jiankun and
          Tu, Tengyao and
          Piao, Jinghua and
          Chang, Yi and
          Li, Yong},
  title = {{Paper2Data}: Large-Scale {LLM} Extraction and Metadata Structuring of Urban Data from Scientific Literature},
  booktitle = {Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.1 (KDD '27)},
  year = {2027},
  publisher = {Association for Computing Machinery},
  location = {San Jose, CA, USA},
  doi = {10.1145/3862868.3871668},
  url = {https://doi.org/10.1145/3862868.3871668}
}
```
