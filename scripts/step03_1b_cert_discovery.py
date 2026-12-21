import os
import sys
import re
from collections import Counter
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_FILE = os.path.join(BASE_DIR, "step2_final_6classes_v4.csv")
REPORT_FILE = os.path.join(BASE_DIR, "step3_1b_cert_discovery_report.txt")

class Logger(object):
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, "w", encoding="utf-8")
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
    def flush(self):
        self.terminal.flush()
        self.log.flush()

sys.stdout = Logger(REPORT_FILE)

print("開始執行 Step 3-1B：v4 純淨母體 (72,700 筆) 由下而上證照與標準漏網探勘...\n")
df = pd.read_csv(INPUT_FILE, usecols=['job_skills', 'job_family'])
total_rows = len(df)
skills_lower = df['job_skills'].fillna('').str.lower()

# 1. 目前 31 項已收錄規則 (25 純個人證照 + 6 管理框架/標準)
existing_31 = {
    'cert_PMP': r'\bpmp\b|project management professional',
    'cert_CAPM': r'\bcapm\b',
    'cert_CSM_PSM': r'certified scrum\s*master|professional scrum master|\bpsm\s*[1i]?\b|\bcsm\b',
    'cert_CISSP': r'\bcissp\b',
    'cert_CISM': r'\bcism\b',
    'cert_CISA': r'\bcisa\b',
    'cert_CompTIA_SecPlus': r'security\+|security plus|\bsec\+\b',
    'cert_CEH': r'\bceh\b|certified ethical hacker',
    'cert_CCSP': r'\bccsp\b',
    'cert_OSCP': r'\boscp\b',
    'cert_CRISC': r'\bcrisc\b',
    'cert_GIAC_GSEC': r'\bgiac\b|\bgsec\b|\bgcih\b|\bgpen\b',
    'cert_AWS': r'aws certified|aws[\s\-]+(?:solutions architect|developer|sysops|devops|cloud practitioner)|aws certification',
    'cert_Azure': r'azure certified|microsoft certified[:\s\-]+azure|\baz-(?:900|104|204|305|400|500)\b|azure[\s\-]+(?:solutions architect|administrator|fundamentals)|azure[\s\-]+(?:developer|devops engineer|security engineer|data engineer|ai engineer)[\s\-]+(?:associate|expert|certif)',
    'cert_GCP': r'google cloud certified|gcp certified|google[\s\-]+(?:professional cloud architect|associate cloud engineer|professional data engineer|professional cloud security|professional cloud devops|cloud digital leader)',
    'cert_CCNA': r'\bccna\b',
    'cert_CCNP': r'\bccnp\b',
    'cert_CompTIA_NetPlus': r'network\+|network plus|\bnet\+\b',
    'cert_CompTIA_APlus': r'comptia a\+|(?<!\w)a\+\s*cert',
    'cert_CKA_K8s': r'\bcka\b|\bckad\b|\bcks\b|certified kubernetes',
    'cert_VMware_VCP': r'\bvcp\b|vmware certified',
    'cert_RHCE_RHCSA': r'\brhce\b|\brhcsa\b',
    'cert_Data_BI': r'databricks certified|snowpro|snowflake[\s\-]+(?:certified|certification)|tableau[\s\-]+(?:certified|desktop specialist|server certified)|power\s*bi[\s\-]+(?:certified|certification)|microsoft certified[:\s\-]+(?:data analyst|power bi|azure data)|\b(?:pl-300|dp-100|dp-203|dp-900|da-100)\b',
    'cert_Salesforce': r'salesforce certified',
    'cert_SAP': r'sap certified',
    'std_ITIL': r'\bitil\b',
    'std_ISO_27001': r'iso[\s/\-]*iec[\s\-]*27001|iso[\s\-]*27001',
    'std_ISO_42001': r'iso[\s/\-]*iec[\s\-]*42001|iso[\s\-]*42001',
    'std_Six_Sigma': r'six sigma|lean six sigma|green belt|black belt',
    'std_PRINCE2': r'\bprince\s*2\b',
    'std_SAFe': r'scaled agile framework|\bsafe\s+(?:agilist|scrum|popm|cert|agile)|\bsafe\b',
}
combined_existing = re.compile('|'.join(existing_31.values()), re.IGNORECASE)

# 2. 針對先前 KWIC 與業界常見候選項目進行實測頻率盤點 (含個人證照 vs. 產業法規對照)
candidates = {
    '[個人證照] PMI-ACP': r'\bpmi[\s\-]*acp\b|agile certified practitioner',
    '[個人證照] PgMP / PfMP': r'\bpgmp\b|\bpfmp\b',
    '[個人證照] CSPO (Product Owner)': r'\bcspo\b|certified scrum product owner',
    '[個人證照] SSCP': r'\bsscp\b',
    '[個人證照] CompTIA CASP+': r'\bcasp\+?\b|comptia advanced security practitioner',
    '[個人證照] CompTIA CySA+': r'\bcysa\+?\b',
    '[個人證照] CompTIA PenTest+': r'pentest\+',
    '[個人證照] CompTIA Linux+': r'linux\+|comptia linux',
    '[個人證照] CompTIA Cloud+': r'cloud\+|comptia cloud',
    '[個人證照] CIPP / CIPM / CIPT': r'\bcipp\b|\bcipm\b|\bcipt\b',
    '[個人證照] Cisco CCIE': r'\bccie\b',
    '[個人證照] CGEIT': r'\bcgeit\b',
    '[個人證照] CCSK': r'\bccsk\b',
    '[個人證照] Terraform Associate': r'terraform associate|hashicorp certified',
    '[個人證照] Docker DCA': r'docker certified|\bdca\b',
    '[個人證照] LPIC': r'\blpic\b',
    '[個人證照] MCSE / MCSA': r'\bmcse\b|\bmcsa\b',
    '[管理框架] TOGAF': r'\btogaf\b',
    '[管理框架] COBIT': r'\bcobit\b',
    '[產業法規] NIST': r'\bnist\b',
    '[產業法規] HIPAA': r'\bhipaa\b',
    '[產業法規] GDPR': r'\bgdpr\b',
    '[產業法規] PCI-DSS': r'pci[\s\-]*dss',
    '[產業法規] SOC 2': r'\bsoc\s*2\b|\bsoc\s*ii\b',
    '[產業法規] FedRAMP': r'\bfedramp\b',
}

print("=== 1. 25 項常見候選證照 / 框架 / 產業法規於 job_skills 實測頻率 ===")
cand_results = []
for name, pat in candidates.items():
    cnt = int(skills_lower.str.contains(pat, regex=True, na=False).sum())
    cand_results.append((name, cnt, cnt / total_rows * 100))

for name, cnt, pct in sorted(cand_results, key=lambda x: x[1], reverse=True):
    print(f"  {name:32s} : {cnt:5,} 筆 ({pct:5.2f}%)")

# 3. 由下而上 (Bottom-Up) 全面挖掘尚未被 31 項規則覆蓋之「疑似證照/標準」技能標籤
root_pat = re.compile(
    r'certif|comptia|\bpmi\b|\bisc2\b|\bisaca\b|\bcisco\b|\biso\s*\d|scrum|vmware|red hat|aws|azure|google cloud|oracle|microsoft|\bgiac\b|\bsans\b|dod\s*8570|iat\s*level|iam\s*level',
    re.IGNORECASE
)

uncovered_counter = Counter()
for raw_s in df['job_skills'].dropna():
    tokens = set(t.strip().lower() for t in str(raw_s).split(',') if t.strip())
    for tok in tokens:
        if root_pat.search(tok) and not combined_existing.search(tok):
            uncovered_counter[tok] += 1

print("\n=== 2. 由下而上探勘：尚未被現有 31 項規則覆蓋之 Top 60 疑似證照/認證標籤 ===")
for rank, (tok, cnt) in enumerate(uncovered_counter.most_common(60), 1):
    print(f"  {rank:2d}. {tok:45s} : {cnt:5,} 筆 ({cnt/total_rows*100:5.2f}%)")

print(f"\n[完成] Step 3-1B 證照探勘報表已儲存至: {REPORT_FILE}")