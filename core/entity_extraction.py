import re
from typing import Dict, List, Any, Optional

DEPARTMENT_KEYWORDS = {
    "Engineering": ["architecture", "code", "sprint", "frontend", "backend", "deploy", "server", "database", "api", "bug", "hotfix", "latency"],
    "Product": ["roadmap", "feature", "ux", "ui", "spec", "release", "requirements", "design", "v2"],
    "Marketing": ["campaign", "branding", "leads", "ad", "social", "press", "launch", "content", "traffic", "nps"],
    "Sales": ["client", "deal", "revenue", "enterprise", "pipeline", "quota", "contract", "customer"],
    "HR": ["headcount", "interview", "candidate", "onboarding", "recruitment", "resume", "offer", "compensation"],
    "Finance": ["budget", "invoice", "q1", "q2", "q3", "q4", "expense", "cost", "forecast", "accounting"],
    "IT & Infrastructure": ["system access", "privileges", "credentials", "hardware", "vpn", "firewall", "security"],
    "Legal & Compliance": ["nda", "audit", "compliance", "policy", "regulatory", "litigation", "clause"]
}

SENSITIVE_KEYWORDS = [
    "password", "credentials", "system access", "confidential", "secret", "private key",
    "unauthorized", "bypass", "admin access", "nda", "classified", "dump"
]

PROJECT_PATTERNS = [
    r'project\s+([A-Za-z0-9_-]+)',
    r'initiative\s+([A-Za-z0-9_-]+)',
    r'sprint\s+([0-9]+)',
    r'v([0-9]+\.[0-9]+)'
]

def extract_domain(email_str: str) -> str:
    """Extracts domain from email address."""
    match = re.search(r'@([\w.-]+)', email_str)
    return match.group(1).lower() if match else "unknown"

def is_external_email(email_str: str, internal_domain: str = "company.com") -> bool:
    """Checks whether an email is external."""
    domain = extract_domain(email_str)
    return internal_domain not in domain

def infer_department(text: str, default: str = "Other") -> str:
    """Infers department from keywords in subject + body."""
    lower_text = text.lower()
    scores: Dict[str, int] = {}
    for dept, kw_list in DEPARTMENT_KEYWORDS.items():
        score = sum(1 for kw in kw_list if kw in lower_text)
        if score > 0:
            scores[dept] = score
    if not scores:
        return default
    return max(scores.items(), key=lambda x: x[1])[0]

def extract_named_projects(text: str) -> List[str]:
    """Extracts project references like 'Project Phoenix'."""
    projects = []
    for pat in PROJECT_PATTERNS:
        matches = re.findall(pat, text, flags=re.IGNORECASE)
        for m in matches:
            val = f"Project {m.capitalize()}" if not m.lower().startswith("project") else m.capitalize()
            if val not in projects:
                projects.append(val)
    return projects

def detect_sensitive_terms(text: str) -> List[str]:
    """Finds any sensitive security/compliance terms."""
    lower_text = text.lower()
    return [term for term in SENSITIVE_KEYWORDS if term in lower_text]

def extract_entities(row: Dict[str, Any]) -> Dict[str, Any]:
    """Extracts all entities from an email record."""
    subject = str(row.get("subject", ""))
    body = str(row.get("body", ""))
    combined = f"{subject} {body}"

    sender_email = str(row.get("from", ""))
    to_email = str(row.get("to", ""))

    projects = extract_named_projects(combined)
    sensitive = detect_sensitive_terms(combined)
    dept = row.get("sender_dept") or infer_department(combined)

    return {
        "sender_domain": extract_domain(sender_email),
        "is_sender_external": is_external_email(sender_email),
        "is_recipient_external": is_external_email(to_email),
        "inferred_department": dept,
        "mentioned_projects": projects,
        "sensitive_terms": sensitive,
        "has_sensitive_content": len(sensitive) > 0
    }
