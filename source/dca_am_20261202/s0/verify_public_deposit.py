"""Verify the public Zenodo record and retain the earliest locally witnessed public timestamp."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import urllib.error
import urllib.request

HERE=Path(__file__).resolve().parent


def digest(path,algo="sha256"):
    return hashlib.new(algo,path.read_bytes()).hexdigest()


def main():
    status_file=HERE/"registration_status.json"
    status=json.loads(status_file.read_text(encoding="utf-8-sig"))
    meta=status["zenodo"]
    doi=meta["reserved_doi"]
    record_id=doi.split(".")[-1]
    api="https://zenodo.org/api/records/"+record_id
    url="https://zenodo.org/records/"+record_id
    request=urllib.request.Request(api,headers={"Accept":"application/json","User-Agent":"LPBF-research-protocol-verifier/1"})
    try:
        with urllib.request.urlopen(request,timeout=20) as response:
            j=json.load(response)
            date=response.headers.get("Date")
    except urllib.error.HTTPError as exc:
        if exc.code in (401,403,404):
            raise SystemExit(f"Public Zenodo record could not be verified (HTTP {exc.code}); no deposit receipt issued.")
        raise
    if str(j.get("id"))!=record_id or j.get("is_published") is not True:
        raise ValueError("Expected a published Zenodo record")
    actual_doi=j.get("doi") or j.get("pids",{}).get("doi",{}).get("identifier")
    if actual_doi!=doi or not j.get("metadata",{}).get("creators"):
        raise ValueError("Public DOI or public creator metadata mismatch")
    listing=j["files"]
    files=listing["entries"] if isinstance(listing,dict) else {f["key"]:f for f in listing}
    checked={}
    for local in meta["uploaded_files"]:
        p=HERE.parent/local["path"]
        md5=digest(p,"md5");file_hash=digest(p)
        if file_hash!=local["sha256"] or files.get(p.name,{}).get("checksum")!="md5:"+md5:
            raise ValueError(f"Published protocol file differs: {p.name}")
        checked[p.name]=file_hash
    protocol_hash=digest(HERE/"protocol_v1.md")
    now=datetime.now(timezone.utc).isoformat()
    path=HERE/"public_deposit.json"
    if path.exists():
        prior=json.loads(path.read_text(encoding="utf-8"))
        if prior["protocol_sha256"]!=protocol_hash or prior["public_files_sha256"]!=checked or prior["doi"]!=doi:
            raise ValueError("Prior public receipt does not match this record")
        record=prior
    else:
        record={"doi":doi,"public_record_url":url,"public_api":api,"protocol_sha256":protocol_hash,
                "published_utc":now,"time_basis":"Earliest verified public access in this workspace, used as a conservative public-by timestamp for all subsequent calculations.",
                "zenodo_record_created":j.get("created"),"zenodo_record_updated":j.get("updated"),
                "public_metadata_publication_date":j["metadata"].get("publication_date"),"http_date":date,
                "public_files_sha256":checked,"creators":j["metadata"]["creators"]}
        with path.open("x",encoding="utf-8") as handle:
            json.dump(record,handle,indent=2,ensure_ascii=False);handle.write("\n")
    meta.update(state="public record verified",creators_status="Verified from published record",
                public_protocol_timestamp=record["published_utc"],public_record_url=url)
    status["before_publication"]=[]
    status["operative_protocol"]["public_timestamp"]=record["published_utc"]
    temp=status_file.with_suffix(".part")
    temp.write_text(json.dumps(status,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    temp.replace(status_file)
    print(doi,record["published_utc"],"public files verified",len(checked))


if __name__=="__main__":
    main()
