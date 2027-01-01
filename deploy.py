"""python deploy.py builds the runtime ZIP. --publish uses Azure Identity, Students and Linux F1 only."""
from pathlib import Path
import sys
import time
import zipfile

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent
TMP = ROOT/".tmp"
ZIP = TMP/"kart.zip"
RUNTIME = {"fastapi","uvicorn","python-dotenv","pydantic","pwdlib[argon2]",
           "psycopg2-binary","groq","numpy","scipy","lightgbm"}


def package():
    TMP.mkdir(exist_ok=True)
    files = ["main.py","backend/agent.py","backend/insights.py","static/index.html","static/style.css",
             "static/app.js","static/analytics.js","data/reports/analytics.json","data/reports/agent.json",
             "data/models/live.npz","data/reports/balanced.json",
             "data/reports/grocery.json","data/reports/retail.json"]
    if (ROOT/"data/reports/outage.json").exists():
        files.append("data/reports/outage.json")
    deps = [line for line in (ROOT/"requirements.txt").read_text().splitlines()
            if line.partition("==")[0] in RUNTIME]
    if len(deps)!=len(RUNTIME):
        raise SystemExit("Check runtime dependencies before publishing")
    with zipfile.ZipFile(ZIP,"w",zipfile.ZIP_DEFLATED) as archive:
        for name in files:
            archive.write(ROOT/name,name)
        archive.writestr("requirements.txt","\n".join(deps)+"\n")
    print("Built",ZIP.name,ZIP.stat().st_size,"bytes",flush=True)


def publish(region,check=False):
    sys.path.insert(0,str(TMP/"azure-sdk"))
    from azure.identity import AuthenticationRecord, InteractiveBrowserCredential, TokenCachePersistenceOptions
    import requests
    cfg = dotenv_values(ROOT/".env")
    keys = ["GROQ_API_KEY",*[f"GROQ_API_KEY_{i}" for i in range(1,5)]]
    settings = {k:cfg[k] for k in ("DATABASE_URL","ADMIN_KEY","GROQ_MODEL",*keys) if cfg.get(k)}
    if "GROQ_FALLBACK_MODELS" in cfg:
        settings["GROQ_FALLBACK_MODELS"] = cfg["GROQ_FALLBACK_MODELS"] or ""
    if not all(k in settings for k in ("DATABASE_URL","ADMIN_KEY")) or not any(k in settings for k in keys):
        raise SystemExit("Missing app configuration")
    saved = TMP/"azure-account.json"
    identity = InteractiveBrowserCredential(
        authentication_record=AuthenticationRecord.deserialize(saved.read_text()) if saved.exists() else None,
        cache_persistence_options=TokenCachePersistenceOptions(name="a2zkart-deploy"),timeout=600)
    scope = "https://management.azure.com/.default"
    if not saved.exists():
        saved.write_text(identity.authenticate(scopes=[scope]).serialize())

    def headers():
        return {"Authorization":"Bearer "+identity.get_token(scope).token}

    def arm(path,body=None,version="2025-03-01",optional=False):
        url = "https://management.azure.com"+path+"?api-version="+version
        r = requests.request("GET" if body is None else "PUT",url,headers=headers(),json=body,timeout=120)
        if optional and r.status_code==404:
            return None
        if not r.ok:
            code = r.json().get("error",{}).get("code","Azure error")
            raise SystemExit(f"{code} (HTTP {r.status_code})")
        return r.json() if r.content else {}

    subs = [s for s in arm("/subscriptions",version="2022-12-01")["value"]
            if s["state"]=="Enabled" and ("student" in s["displayName"].lower()
                or s.get("subscriptionPolicies",{}).get("quotaId","").lower().startswith("azureforstudents"))]
    if len(subs)!=1:
        raise SystemExit("Expected exactly one enabled student subscription. No changes made.")
    if check:
        print("One enabled student subscription found. No Azure resources modified.")
        return
    base = "/subscriptions/"+subs[0]["subscriptionId"]
    if region!="indiasouthcentral":
        raise SystemExit("This deployment targets India South Central only.")
    group = base+"/resourceGroups/a2zkart-india"
    provider = group+"/providers/Microsoft.Web"
    plan = provider+"/serverfarms/kart-f1"
    rg = arm(group,version="2021-04-01",optional=True)
    if rg and rg.get("tags",{}).get("project")!="a2zkart-india":
        raise SystemExit("Existing group is not managed by this deployment")
    if not rg:
        tags = {"project":"a2zkart-india","site":"a2zkart"}
        rg = arm(group,dict(location=region,tags=tags),version="2021-04-01")
    site = provider+"/sites/a2zkart"
    current = arm(plan,optional=True)
    if current is None:
        arm(plan,dict(location=region,kind="linux",sku=dict(name="F1",tier="Free"),properties=dict(reserved=True)))
    current = arm(plan)
    if current["sku"]["name"]!="F1" or not current["properties"]["reserved"]:
        raise SystemExit("Only Linux Free F1 is supported")
    existing = arm(site,optional=True)
    if existing and existing["properties"]["serverFarmId"].lower()!=plan.lower():
        raise SystemExit("Refusing to change an existing site on a different plan")
    settings.update(SCM_DO_BUILD_DURING_DEPLOYMENT="true",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
    config = dict(linuxFxVersion="PYTHON|3.12",alwaysOn=False,ftpsState="Disabled",minTlsVersion="1.2",
                  appCommandLine="python -m uvicorn main:app --host 0.0.0.0 --port 8000 --workers 1",
                  appSettings=[dict(name=k,value=v) for k,v in settings.items()])
    arm(site,dict(location=current["location"],kind="app,linux",
                  properties=dict(serverFarmId=plan,httpsOnly=True,siteConfig=config)))
    host = arm(site)["properties"]["defaultHostName"]
    if host!="a2zkart.azurewebsites.net":
        raise SystemExit("Unexpected App Service hostname")
    scm = host.replace(".", ".scm.",1)
    print("Publishing on Free F1",host,flush=True)
    with ZIP.open("rb") as body:
        r = requests.post(f"https://{scm}/api/zipdeploy?isAsync=true",data=body,timeout=180,
                          headers={**headers(),"Content-Type":"application/zip"})
        r.raise_for_status()
    for _ in range(80):
        time.sleep(5)
        status = requests.get(f"https://{scm}/api/deployments/latest",headers=headers(),timeout=30)
        if status.ok and status.json().get("status")==4:
            break
        if status.ok and status.json().get("status")==3:
            raise SystemExit("Azure build failed")
    else:
        raise SystemExit("Azure build has not completed")
    for _ in range(40):
        try:
            url = "https://"+host
            if (requests.get(url+"/health",timeout=15).json().get("status")=="ok" and
                requests.get(url+"/admin/analytics/real",timeout=15).status_code==403 and
                requests.get(url+"/analytics/synthetic",timeout=15).json()["business"]):
                print("Verified",url)
                return
        except (requests.RequestException,ValueError,KeyError):
            pass
        time.sleep(6)
    raise SystemExit("Deployment health checks did not pass")


if __name__=="__main__":
    package()
    if "--check" in sys.argv:
        publish(None,check=True)
    elif "--publish" in sys.argv:
        publish(sys.argv[2] if len(sys.argv)>2 else "indiasouthcentral")

