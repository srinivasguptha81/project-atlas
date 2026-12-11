import json
import sys
from pathlib import Path

data = json.loads((Path(__file__).parent / "handover.json").read_text(encoding="utf-8"))
section = sys.argv[1] if len(sys.argv) > 1 else "all"

if section in ("all", "verified"):
    print("=== VERIFIED FACTS ===")
    for item in data["verifiedFacts"]:
        print(f"- [{item['id']}] {item['fact']} (Citations: {', '.join(item['citations'])})")

if section in ("all", "false", "outdated"):
    print("\n=== OUTDATED / FALSE CLAIMS ===")
    for item in data["outdatedOrFalseClaims"]:
        print(f"- [{item['id']}] Claim: {item['claim']}\n  Truth: {item['truth']} (Verified: {', '.join(item['verifiedBy'])})")

if section in ("all", "next"):
    print("\n=== KEY FILES & NEXT ACTIONS ===")
    print("Files:", ", ".join(data["keyFiles"]))
    for act in data["nextActions"]:
        print(f"- {act}")
