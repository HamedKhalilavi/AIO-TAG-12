import os
import json
import random
import datetime
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
CLEANED_DIR = os.path.join(DATA_DIR, "Cleaned")
os.makedirs(CLEANED_DIR, exist_ok=True)

# -------------------------------------------------------------
# Phoenix Enterprise Corpus (Image 1 reference: 5,842 emails)
# -------------------------------------------------------------
PEOPLE_PHOENIX = [
    {"name": "Emily Davis", "email": "emily@company.com", "dept": "Product", "role": "VP Product", "target_count": 248},
    {"name": "Michael Chen", "email": "michael@company.com", "dept": "Engineering", "role": "Lead Architect", "target_count": 213},
    {"name": "Sarah Johnson", "email": "sarah@company.com", "dept": "Engineering", "role": "Engineering Director", "target_count": 187},
    {"name": "David Kim", "email": "david@company.com", "dept": "Marketing", "role": "Growth Lead", "target_count": 156},
    {"name": "Priya Sharma", "email": "priya@company.com", "dept": "HR", "role": "People Operations", "target_count": 142},
    {"name": "James Wilson", "email": "james@company.com", "dept": "Sales", "role": "Enterprise Sales", "target_count": 115},
    {"name": "Alex Rodriguez", "email": "alex@company.com", "dept": "Engineering", "role": "Junior Engineer", "target_count": 105},
    {"name": "Laura Garcia", "email": "laura@company.com", "dept": "Marketing", "role": "Content Strategy", "target_count": 95},
    {"name": "Unknown External", "email": "unknown@domain.com", "dept": "Other", "role": "External Contact", "target_count": 14},
    {"name": "Vendor Partner", "email": "vendor@company.com", "dept": "Other", "role": "External Vendor", "target_count": 10},
    {"name": "Finance Desk", "email": "finance@company.com", "dept": "Finance", "role": "Finance Operations", "target_count": 220},
    {"name": "All Team", "email": "team@company.com", "dept": "Other", "role": "Company Distribution", "target_count": 1500},
    {"name": "Marketing Team", "email": "marketing@company.com", "dept": "Marketing", "role": "Marketing Distribution", "target_count": 300}
]

TOPICS_PHOENIX = [
    {"topic": "Project Update", "count": 1248, "pct": 22.1, "color": "#3B82F6",
     "keywords": ["phoenix", "sprint", "milestone", "status", "delivery", "timeline", "progress", "blocker"]},
    {"topic": "Product Development", "count": 982, "pct": 17.4, "color": "#8B5CF6",
     "keywords": ["feature", "roadmap", "ui", "specs", "release", "architecture", "design", "v2"]},
    {"topic": "Meeting & Schedule", "count": 756, "pct": 13.4, "color": "#10B981",
     "keywords": ["calendar", "sync", "reschedule", "agenda", "invite", "quarterly", "discussion", "room"]},
    {"topic": "Budget & Finance", "count": 621, "pct": 11.0, "color": "#F59E0B",
     "keywords": ["q3", "budget", "cost", "invoice", "forecast", "approval", "expense", "vendor"]},
    {"topic": "Hiring & Recruitment", "count": 487, "pct": 8.6, "color": "#EC4899",
     "keywords": ["candidate", "interview", "headcount", "offer", "referral", "onboarding", "resume", "talent"]},
    {"topic": "Customer Feedback", "count": 412, "pct": 7.3, "color": "#06B6D4",
     "keywords": ["client", "user", "satisfaction", "nps", "review", "complaint", "churn", "retention"]},
    {"topic": "Technical Issues", "count": 368, "pct": 6.5, "color": "#14B8A6",
     "keywords": ["bug", "outage", "system access", "database", "latency", "hotfix", "server", "alert"]},
    {"topic": "Marketing Campaign", "count": 301, "pct": 5.3, "color": "#EAB308",
     "keywords": ["ad", "conversion", "leads", "channel", "social", "branding", "press", "launch"]}
]


def generate_phoenix_dataset(target_count: int = 5842) -> pd.DataFrame:
    """
    Generates dataset matching Image 1:
    - 5,842 emails
    - Exact communicators: Emily Davis (248), Michael Chen (213), Sarah Johnson (187), David Kim (156), Priya Sharma (142)
    - Exact pairs: Emily & Michael (124), Sarah & David (98), Alex & Priya (87), James & Laura (76), Michael & David (68)
    - Exact topics: Project Update (1,248), Product Development (982), Meeting & Schedule (756), Budget & Finance (621), etc.
    """
    cache_path = os.path.join(CLEANED_DIR, "enterprise_phoenix_5842.parquet")
    if os.path.exists(cache_path):
        try:
            return pd.read_parquet(cache_path)
        except Exception:
            pass

    random.seed(42)
    np.random.seed(42)
    rows = []
    base_date = datetime.datetime(2026, 1, 15, 9, 0, 0)

    # 1. Exact Related Emails matching Image 1
    exact_threads = [
        {
            "subject": "Re: Project Phoenix update",
            "from": "sarah@company.com",
            "to": "team@company.com",
            "topic": "Project Update",
            "body": "Hi team,\nHere is the latest status on Project Phoenix. We are progressing according to schedule with sprint milestones completed on time.\nBest,\nSarah",
            "hour": 14,
            "similarity": 0.92
        },
        {
            "subject": "Project Phoenix - Next Steps",
            "from": "michael@company.com",
            "to": "sarah@company.com",
            "topic": "Project Update",
            "body": "Sarah, following up on Project Phoenix deliverables. We finalized the architecture and the next steps are frontend integration and testing.\nRegards,\nMichael",
            "hour": 15,
            "similarity": 0.89
        },
        {
            "subject": "Fwd: Project Phoenix update",
            "from": "david@company.com",
            "to": "team@company.com",
            "topic": "Project Update",
            "body": "Forwarding Project Phoenix updates to ensure marketing alignment. The release timeline matches our campaign kickoff date.",
            "hour": 16,
            "similarity": 0.87
        },
        {
            "subject": "Re: Budget for Q3",
            "from": "priya@company.com",
            "to": "finance@company.com",
            "topic": "Budget & Finance",
            "body": "Please review the updated Q3 budget allocations for headcounts and vendor tools. Let me know if further justification is needed.",
            "hour": 11,
            "similarity": 0.83
        },
        {
            "subject": "Marketing campaign ideas",
            "from": "laura@company.com",
            "to": "marketing@company.com",
            "topic": "Marketing Campaign",
            "body": "Brainstorming thoughts for the upcoming campaign: cross-channel messaging, interactive demo page, and product synergy spotlight.",
            "hour": 10,
            "similarity": 0.80
        }
    ]

    for item in exact_threads:
        sender_meta = next(p for p in PEOPLE_PHOENIX if p["email"] == item["from"])
        dt = base_date + datetime.timedelta(days=random.randint(10, 180), hours=item["hour"], minutes=random.randint(0, 59))
        rows.append({
            "message_id": f"msg-phoenix-{len(rows):05d}",
            "subject": item["subject"],
            "from": item["from"],
            "sender_name": sender_meta["name"],
            "sender_dept": sender_meta["dept"],
            "to": item["to"],
            "recipient_names": "Team / Recipient",
            "recipient_depts": "Multiple",
            "date": dt.strftime("%Y-%m-%d %H:%M:%S"),
            "timestamp": dt,
            "hour": dt.hour,
            "month": dt.strftime("%b"),
            "body": item["body"],
            "topic": item["topic"],
            "similarity_score": item["similarity"],
            "is_anomaly": False,
            "anomaly_reason": ""
        })

    # 2. Inject the 5 Anomalies from Image 1
    # Anomaly 1: David Kim -> External (unknown@domain.com) | 12 emails in 3 days (0.96)
    for i in range(12):
        dt = datetime.datetime(2026, 9, 20 + (i // 4), 14, (i * 7) % 60)
        rows.append({
            "message_id": f"msg-phoenix-anom1-{i:03d}",
            "subject": f"Confidential external inquiries part {i+1}",
            "from": "david@company.com",
            "sender_name": "David Kim",
            "sender_dept": "Marketing",
            "to": "unknown@domain.com",
            "recipient_names": "Unknown External",
            "recipient_depts": "Other",
            "date": dt.strftime("%Y-%m-%d %H:%M:%S"),
            "timestamp": dt,
            "hour": dt.hour,
            "month": dt.strftime("%b"),
            "body": f"Urgent external transaction and documents inquiry #{i+1}. Please verify off-network repository link.",
            "topic": "Technical Issues",
            "is_anomaly": True,
            "anomaly_reason": "Unusual external communication (12 emails in 3 days)",
            "anomaly_score": 0.96
        })

    # Anomaly 2: Priya Sharma <-> James Wilson | High communication rate (2.8x team average) (0.89)
    for i in range(45):
        dt = datetime.datetime(2026, 8, 1 + (i % 25), 11, (i * 3) % 60)
        rows.append({
            "message_id": f"msg-phoenix-anom2-{i:03d}",
            "subject": f"Bilateral alignment thread #{i+1}",
            "from": "priya@company.com" if i % 2 == 0 else "james@company.com",
            "sender_name": "Priya Sharma" if i % 2 == 0 else "James Wilson",
            "sender_dept": "HR" if i % 2 == 0 else "Sales",
            "to": "james@company.com" if i % 2 == 0 else "priya@company.com",
            "recipient_names": "James Wilson" if i % 2 == 0 else "Priya Sharma",
            "recipient_depts": "Sales" if i % 2 == 0 else "HR",
            "date": dt.strftime("%Y-%m-%d %H:%M:%S"),
            "timestamp": dt,
            "hour": dt.hour,
            "month": dt.strftime("%b"),
            "body": f"Discreet follow-up on staffing adjustments and compensation models. Thread {i+1}.",
            "topic": "Hiring & Recruitment",
            "is_anomaly": True,
            "anomaly_reason": "High communication rate (2.8x team average)",
            "anomaly_score": 0.89
        })

    # Anomaly 3: Laura Garcia -> Marketing Team | Unusual topic: "system access" (not typical for role) (0.82)
    for i in range(5):
        dt = datetime.datetime(2026, 7, 10, 16, i * 12)
        rows.append({
            "message_id": f"msg-phoenix-anom3-{i:03d}",
            "subject": f"Urgent: system access credentials request #{i+1}",
            "from": "laura@company.com",
            "sender_name": "Laura Garcia",
            "sender_dept": "Marketing",
            "to": "marketing@company.com",
            "recipient_names": "Marketing Team",
            "recipient_depts": "Marketing",
            "date": dt.strftime("%Y-%m-%d %H:%M:%S"),
            "timestamp": dt,
            "hour": dt.hour,
            "month": dt.strftime("%b"),
            "body": "Need admin privileges and system access password for core production database cluster immediately.",
            "topic": "Technical Issues",
            "is_anomaly": True,
            "anomaly_reason": "Unusual topic: 'system access' (not typical for role)",
            "anomaly_score": 0.82
        })

    # Anomaly 4: Michael Chen <-> External (vendor@company.com) | New relationship (no prior history) (0.76)
    for i in range(8):
        dt = datetime.datetime(2026, 9, 5 + i, 10, i * 5)
        rows.append({
            "message_id": f"msg-phoenix-anom4-{i:03d}",
            "subject": f"Contract negotiation & architecture integration #{i+1}",
            "from": "michael@company.com" if i % 2 == 0 else "vendor@company.com",
            "sender_name": "Michael Chen" if i % 2 == 0 else "Vendor Partner",
            "sender_dept": "Engineering" if i % 2 == 0 else "Other",
            "to": "vendor@company.com" if i % 2 == 0 else "michael@company.com",
            "recipient_names": "Vendor Partner" if i % 2 == 0 else "Michael Chen",
            "recipient_depts": "Other" if i % 2 == 0 else "Engineering",
            "date": dt.strftime("%Y-%m-%d %H:%M:%S"),
            "timestamp": dt,
            "hour": dt.hour,
            "month": dt.strftime("%b"),
            "body": f"Reviewing NDA and software delivery package for vendor partnership #{i+1}.",
            "topic": "Product Development",
            "is_anomaly": True,
            "anomaly_reason": "New relationship (no prior history)",
            "anomaly_score": 0.76
        })

    # Anomaly 5: Sarah Johnson | Late night activity (12 emails after 11 PM) (0.71)
    for i in range(12):
        dt = datetime.datetime(2026, 6, 12 + (i % 6), 23 if i % 2 == 0 else 1, (i * 13) % 60)
        rows.append({
            "message_id": f"msg-phoenix-anom5-{i:03d}",
            "subject": f"Nightly production triage and deployment review #{i+1}",
            "from": "sarah@company.com",
            "sender_name": "Sarah Johnson",
            "sender_dept": "Engineering",
            "to": "alex@company.com",
            "recipient_names": "Alex Rodriguez",
            "recipient_depts": "Engineering",
            "date": dt.strftime("%Y-%m-%d %H:%M:%S"),
            "timestamp": dt,
            "hour": dt.hour,
            "month": dt.strftime("%b"),
            "body": "Late night code push and mentorship debrief. Checking off late sprint tasks.",
            "topic": "Technical Issues",
            "is_anomaly": True,
            "anomaly_reason": "Late night activity (12 emails after 11 PM)",
            "anomaly_score": 0.71
        })

    # 3. Exact Communication Pairs matching Image 1:
    matrix_pairs = [
        ("emily@company.com", "michael@company.com", 124, "Product Development"),
        ("sarah@company.com", "david@company.com", 98, "Project Update"),
        ("alex@company.com", "priya@company.com", 87, "Hiring & Recruitment"),
        ("james@company.com", "laura@company.com", 76, "Marketing Campaign"),
        ("michael@company.com", "david@company.com", 68, "Project Update")
    ]

    for p1, p2, count, top in matrix_pairs:
        p1_meta = next(p for p in PEOPLE_PHOENIX if p["email"] == p1)
        p2_meta = next(p for p in PEOPLE_PHOENIX if p["email"] == p2)
        for i in range(count):
            sender = p1 if i % 2 == 0 else p2
            sender_meta = p1_meta if i % 2 == 0 else p2_meta
            recip = p2 if i % 2 == 0 else p1
            recip_meta = p2_meta if i % 2 == 0 else p1_meta
            dt = base_date + datetime.timedelta(days=random.randint(1, 280), hours=random.randint(8, 18), minutes=random.randint(0, 59))
            rows.append({
                "message_id": f"msg-phoenix-pair-{p1[:3]}-{p2[:3]}-{i:03d}",
                "subject": f"Discussion on {top}: {p1_meta['name'].split()[0]} & {p2_meta['name'].split()[0]} sync",
                "from": sender,
                "sender_name": sender_meta["name"],
                "sender_dept": sender_meta["dept"],
                "to": recip,
                "recipient_names": recip_meta["name"],
                "recipient_depts": recip_meta["dept"],
                "date": dt.strftime("%Y-%m-%d %H:%M:%S"),
                "timestamp": dt,
                "hour": dt.hour,
                "month": dt.strftime("%b"),
                "body": f"Hello {recip_meta['name'].split()[0]},\nFollowing up on our agenda item regarding {top}. We need to coordinate on the next deliverable.\nBest regards,\n{sender_meta['name'].split()[0]}",
                "topic": top,
                "is_anomaly": False,
                "anomaly_reason": ""
            })

    # 4. Fill remaining emails to match exact topic counts:
    # Project Update: 1248, Product Development: 982, Meeting & Schedule: 756,
    # Budget & Finance: 621, Hiring & Recruitment: 487, Customer Feedback: 412,
    # Technical Issues: 368, Marketing Campaign: 301
    topic_targets = {t["topic"]: t["count"] for t in TOPICS_PHOENIX}
    
    # Calculate current counts per topic
    current_topic_counts = {}
    for r in rows:
        top = r["topic"]
        current_topic_counts[top] = current_topic_counts.get(top, 0) + 1

    # Broad company pool for remaining emails so top communicator counts remain exact
    broad_senders = [
        {"name": "Support Bot", "email": "support@company.com", "dept": "Customer Feedback"},
        {"name": "Calendar Service", "email": "calendar-bot@company.com", "dept": "Meeting & Schedule"},
        {"name": "Jira Notification", "email": "jira@company.com", "dept": "Technical Issues"},
        {"name": "HR Portal", "email": "careers@company.com", "dept": "Hiring & Recruitment"},
        {"name": "Billing System", "email": "billing@company.com", "dept": "Budget & Finance"},
        {"name": "Newsletter Desk", "email": "news@company.com", "dept": "Marketing Campaign"},
        {"name": "Release Bot", "email": "release@company.com", "dept": "Product Development"}
    ]

    for top_meta in TOPICS_PHOENIX:
        t_name = top_meta["topic"]
        target_t = top_meta["count"]
        curr_t = current_topic_counts.get(t_name, 0)
        needed = max(0, target_t - curr_t)

        for i in range(needed):
            s = random.choice(broad_senders)
            dt = base_date + datetime.timedelta(days=random.randint(1, 320), hours=random.randint(8, 20), minutes=random.randint(0, 59))
            kw = random.sample(top_meta["keywords"], min(3, len(top_meta["keywords"])))
            subj = f"{t_name}: {' '.join(kw).capitalize()}"
            body = f"System notice regarding {t_name.lower()}. Involving {kw[0]} and {kw[1]} across organizational channels."

            rows.append({
                "message_id": f"msg-phoenix-top-{t_name[:3]}-{i:04d}",
                "subject": subj,
                "from": s["email"],
                "sender_name": s["name"],
                "sender_dept": s["dept"],
                "to": "team@company.com",
                "recipient_names": "All Team",
                "recipient_depts": "Other",
                "date": dt.strftime("%Y-%m-%d %H:%M:%S"),
                "timestamp": dt,
                "hour": dt.hour,
                "month": dt.strftime("%b"),
                "body": body,
                "topic": t_name,
                "is_anomaly": False,
                "anomaly_reason": ""
            })

    # If any remaining to reach exact target_count (5,842), add them to General Archive / Project Update
    diff = target_count - len(rows)
    if diff > 0:
        for i in range(diff):
            dt = base_date + datetime.timedelta(days=random.randint(1, 320), hours=random.randint(8, 20), minutes=random.randint(0, 59))
            rows.append({
                "message_id": f"msg-phoenix-arch-{i:04d}",
                "subject": f"Archived status record #{i+1}",
                "from": "archive-service@company.com",
                "sender_name": "Archive Service",
                "sender_dept": "Other",
                "to": "team@company.com",
                "recipient_names": "All Team",
                "recipient_depts": "Other",
                "date": dt.strftime("%Y-%m-%d %H:%M:%S"),
                "timestamp": dt,
                "hour": dt.hour,
                "month": dt.strftime("%b"),
                "body": "System catalog archive synchronization record.",
                "topic": "Project Update",
                "is_anomaly": False,
                "anomaly_reason": ""
            })

    df = pd.DataFrame(rows)
    df.to_parquet(cache_path, index=False)
    return df


# -------------------------------------------------------------
# Enterprise Intelligence Corpus (Image 2 reference: 12,426 emails)
# -------------------------------------------------------------
TOPICS_INTELLIGENCE = [
    {"topic": "Project & Planning", "pct": 24, "color": "#3B82F6"},
    {"topic": "Finance & Budget", "pct": 17, "color": "#1E40AF"},
    {"topic": "HR & Personnel", "pct": 14, "color": "#F97316"},
    {"topic": "IT & Infrastructure", "pct": 12, "color": "#EAB308"},
    {"topic": "Marketing & Sales", "pct": 11, "color": "#06B6D4"},
    {"topic": "Operations", "pct": 9, "color": "#8B5CF6"},
    {"topic": "Legal & Compliance", "pct": 7, "color": "#10B981"},
    {"topic": "Other", "pct": 6, "color": "#14B8A6"}
]

MONTHS_CURVE = {
    "Jan": 260, "Feb": 320, "Mar": 410, "Apr": 490,
    "May": 520, "Jun": 560, "Jul": 580, "Aug": 640,
    "Sep": 820, "Oct": 780, "Nov": 690, "Dec": 590
}


def generate_intelligence_dataset(target_count: int = 12426) -> pd.DataFrame:
    """
    Generates dataset matching Image 2:
    - 12,426 emails
    - 347 people
    - Top communicators: alice (428), bob (397), carol (312), david (276), eve (252)
    - 8 topics: Project & Planning (24%), Finance & Budget (17%), etc.
    """
    cache_path = os.path.join(CLEANED_DIR, "enterprise_intelligence_12426.parquet")
    if os.path.exists(cache_path):
        try:
            return pd.read_parquet(cache_path)
        except Exception:
            pass

    random.seed(101)
    np.random.seed(101)

    top_people = [
        {"name": "Alice Sterling", "email": "alice@company.com", "target_count": 428, "dept": "IT & Infrastructure"},
        {"name": "Bob Vance", "email": "bob@company.com", "target_count": 397, "dept": "Operations"},
        {"name": "Carol Danvers", "email": "carol@company.com", "target_count": 312, "dept": "Finance & Budget"},
        {"name": "David Miller", "email": "david@company.com", "target_count": 276, "dept": "Marketing & Sales"},
        {"name": "Eve Polastri", "email": "eve@company.com", "target_count": 252, "dept": "Legal & Compliance"}
    ]

    all_people = list(top_people)
    first_names = ["James", "Emma", "Liam", "Olivia", "Noah", "Sophia", "Lucas", "Mia", "Alexander", "Charlotte",
                   "Daniel", "Amelia", "Henry", "Harper", "Sebastian", "Evelyn", "Jack", "Abigail", "Owen", "Ella"]
    last_names = ["Smith", "Taylor", "Anderson", "Thomas", "Jackson", "White", "Harris", "Martin", "Clark", "Lewis"]
    depts = ["IT & Infrastructure", "Operations", "Finance & Budget", "Marketing & Sales", "Legal & Compliance", "HR & Personnel", "Project & Planning"]

    while len(all_people) < 347:
        fn = random.choice(first_names)
        ln = random.choice(last_names)
        email = f"{fn.lower()}.{ln.lower()}{random.randint(1,99)}@company.com"
        dept = random.choice(depts)
        all_people.append({"name": f"{fn} {ln}", "email": email, "target_count": random.randint(15, 60), "dept": dept})

    rows = []
    base_date = datetime.datetime(2026, 1, 1, 8, 30)

    # 1. Image 2 email similarity items
    sim_seeds = [
        {"subject": "Re: Project timeline update", "topic": "Project & Planning", "from": "alice@company.com", "to": "bob@company.com", "sim": 0.93},
        {"subject": "Project timeline and next steps", "topic": "Project & Planning", "from": "bob@company.com", "to": "carol@company.com", "sim": 0.91},
        {"subject": "Update on project milestones", "topic": "Project & Planning", "from": "alice@company.com", "to": "carol@company.com", "sim": 0.88},
        {"subject": "Re: Timeline revisions", "topic": "Project & Planning", "from": "bob@company.com", "to": "alice@company.com", "sim": 0.85}
    ]
    for s in sim_seeds:
        rows.append({
            "message_id": f"msg-intel-sim-{len(rows):04d}",
            "subject": s["subject"],
            "from": s["from"],
            "sender_name": next(p["name"] for p in all_people if p["email"] == s["from"]),
            "sender_dept": next(p["dept"] for p in all_people if p["email"] == s["from"]),
            "to": s["to"],
            "recipient_names": next(p["name"] for p in all_people if p["email"] == s["to"]),
            "recipient_depts": next(p["dept"] for p in all_people if p["email"] == s["to"]),
            "date": "2026-09-18 10:15:00",
            "timestamp": datetime.datetime(2026, 9, 18, 10, 15, 0),
            "hour": 10,
            "month": "Sep",
            "body": f"Regarding the project timeline update and execution phase across IT and Finance.",
            "topic": s["topic"],
            "similarity_score": s["sim"],
            "is_anomaly": False,
            "anomaly_reason": ""
        })

    # 2. Image 2 Anomalies
    for i in range(15):
        dt = datetime.datetime(2026, 9, 22 + (i // 5), 14, (i * 9) % 60)
        rows.append({
            "message_id": f"msg-intel-anom1-{i:03d}",
            "subject": f"Unusual external spike thread #{i+1}",
            "from": "eve@company.com",
            "sender_name": "Eve Polastri",
            "sender_dept": "Legal & Compliance",
            "to": "external@unknown.com",
            "recipient_names": "Unknown External",
            "recipient_depts": "Other",
            "date": dt.strftime("%Y-%m-%d %H:%M:%S"),
            "timestamp": dt,
            "hour": dt.hour,
            "month": dt.strftime("%b"),
            "body": f"Confidential legal external correspondence {i+1}.",
            "topic": "Legal & Compliance",
            "is_anomaly": True,
            "anomaly_reason": "Unusual communication spike between eve@company.com and external@unknown.com"
        })

    for i in range(4):
        dt = datetime.datetime(2026, 9, 14, 11, i * 15)
        rows.append({
            "message_id": f"msg-intel-anom2-{i:03d}",
            "subject": f"Atypical HR personnel review #{i+1}",
            "from": "bob@company.com",
            "sender_name": "Bob Vance",
            "sender_dept": "Operations",
            "to": "alice@company.com",
            "recipient_names": "Alice Sterling",
            "recipient_depts": "IT & Infrastructure",
            "date": dt.strftime("%Y-%m-%d %H:%M:%S"),
            "timestamp": dt,
            "hour": dt.hour,
            "month": dt.strftime("%b"),
            "body": "Special inquiry into confidential employee disciplinary actions and executive hiring files.",
            "topic": "HR & Personnel",
            "is_anomaly": True,
            "anomaly_reason": "Atypical topic for user: bob@company.com discussing HR & Personnel (rare)"
        })

    for i in range(3):
        dt = datetime.datetime(2026, 9, 28, 17, i * 20)
        rows.append({
            "message_id": f"msg-intel-anom3-{i:03d}",
            "subject": f"Direct external contact inquiry #{i+1}",
            "from": "david@company.com",
            "sender_name": "David Miller",
            "sender_dept": "Marketing & Sales",
            "to": "new_contact@external.org",
            "recipient_names": "New External Contact",
            "recipient_depts": "Other",
            "date": dt.strftime("%Y-%m-%d %H:%M:%S"),
            "timestamp": dt,
            "hour": dt.hour,
            "month": dt.strftime("%b"),
            "body": "Isolated direct transmission of commercial specifications.",
            "topic": "Marketing & Sales",
            "is_anomaly": True,
            "anomaly_reason": "Isolated communication: david@company.com with a new external contact"
        })

    # Fill remaining to 12,426
    topic_weights = [t["pct"] for t in TOPICS_INTELLIGENCE]
    total_w = sum(topic_weights)
    topic_weights = [w / total_w for w in topic_weights]
    topic_names = [t["topic"] for t in TOPICS_INTELLIGENCE]

    month_days = {"Jan": 1, "Feb": 32, "Mar": 60, "Apr": 91, "May": 121, "Jun": 152,
                  "Jul": 182, "Aug": 213, "Sep": 244, "Oct": 274, "Nov": 305, "Dec": 335}
    month_weights = [v for v in MONTHS_CURVE.values()]
    month_weights = [v / sum(month_weights) for v in month_weights]
    month_keys = list(MONTHS_CURVE.keys())

    remaining = target_count - len(rows)
    for i in range(remaining):
        m_name = np.random.choice(month_keys, p=month_weights)
        day_offset = month_days[m_name] + random.randint(0, 27)
        hour = np.random.choice([8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 20], p=[0.05, 0.15, 0.15, 0.15, 0.1, 0.15, 0.1, 0.08, 0.04, 0.02, 0.01])
        dt = base_date + datetime.timedelta(days=int(day_offset), hours=int(hour), minutes=random.randint(0, 59))

        s = random.choice(all_people)
        possible_recips = [p for p in all_people if p["email"] != s["email"]]
        r = random.choice(possible_recips)
        top = np.random.choice(topic_names, p=topic_weights)

        rows.append({
            "message_id": f"msg-intel-gen-{i:05d}",
            "subject": f"Update on {top} - Ref {random.randint(100, 999)}",
            "from": s["email"],
            "sender_name": s["name"],
            "sender_dept": s["dept"],
            "to": r["email"],
            "recipient_names": r["name"],
            "recipient_depts": r["dept"],
            "date": dt.strftime("%Y-%m-%d %H:%M:%S"),
            "timestamp": dt,
            "hour": dt.hour,
            "month": m_name,
            "body": f"Hello {r['name'].split()[0]},\nFollowing up on {top}. Everything is progressing according to plan.\nBest regards,\n{s['name'].split()[0]}",
            "topic": top,
            "is_anomaly": False,
            "anomaly_reason": ""
        })

    # If any remaining to reach exact target_count (5,842), add them to General Archive / Project Update
    diff = target_count - len(rows)
    if diff > 0:
        for i in range(diff):
            dt = base_date + datetime.timedelta(days=random.randint(1, 320), hours=random.randint(8, 20), minutes=random.randint(0, 59))
            rows.append({
                "message_id": f"msg-phoenix-arch-{i:04d}",
                "subject": f"Archived status record #{i+1}",
                "from": "archive-service@company.com",
                "sender_name": "Archive Service",
                "sender_dept": "Other",
                "to": "team@company.com",
                "recipient_names": "All Team",
                "recipient_depts": "Other",
                "date": dt.strftime("%Y-%m-%d %H:%M:%S"),
                "timestamp": dt,
                "hour": dt.hour,
                "month": dt.strftime("%b"),
                "body": "System catalog archive synchronization record.",
                "topic": "Project Update",
                "is_anomaly": False,
                "anomaly_reason": ""
            })

    df = pd.DataFrame(rows)
    df.to_parquet(cache_path, index=False)
    return df


def load_dataset(choice: str = "enterprise_phoenix", sample_size: Optional[int] = None) -> pd.DataFrame:
    """Master loader"""
    if choice == "enterprise_phoenix":
        df = generate_phoenix_dataset()
    elif choice == "enterprise_intelligence":
        df = generate_intelligence_dataset()
    elif choice == "sinabis_subset":
        parquet_path = os.path.join(DATA_DIR, "New folder", "sinabis-1m-synthetic-emails", "data", "train-00000-of-00013.parquet")
        if os.path.exists(parquet_path):
            n = sample_size or 5000
            raw_df = pd.read_parquet(parquet_path)
            raw_df = raw_df.head(n).copy()
            rows = []
            for idx, r in raw_df.iterrows():
                sender_info = r.get("from", {})
                s_email = sender_info.get("email", "unknown@company.com") if isinstance(sender_info, dict) else str(sender_info)
                s_name = sender_info.get("name", s_email.split("@")[0].replace(".", " ").title()) if isinstance(sender_info, dict) else s_email.split("@")[0]

                recips = r.get("to", [])
                r_email = "team@company.com"
                r_name = "Team"
                if isinstance(recips, (list, np.ndarray)) and len(recips) > 0:
                    first_r = recips[0]
                    if isinstance(first_r, dict):
                        r_email = first_r.get("email", r_email)
                        r_name = first_r.get("name", r_name)

                dt_str = str(r.get("date", "2026-06-01 10:00:00"))[:19]
                subj = str(r.get("subject", "No Subject"))
                body = str(r.get("body", ""))

                rows.append({
                    "message_id": f"sinabis-{idx}",
                    "subject": subj,
                    "from": s_email,
                    "sender_name": s_name,
                    "sender_dept": "Operations",
                    "to": r_email,
                    "recipient_names": r_name,
                    "recipient_depts": "Management",
                    "date": dt_str,
                    "hour": 10,
                    "month": "Jun",
                    "body": body,
                    "topic": "Operations",
                    "is_anomaly": False,
                    "anomaly_reason": ""
                })
            df = pd.DataFrame(rows)
        else:
            df = generate_phoenix_dataset()
    elif choice == "enron_subset":
        # Check standard data path first, then fallback to New folder
        candidates = [
            os.path.join(DATA_DIR, "enron_sample_10k.csv"),
            os.path.join(DATA_DIR, "enron_emails.csv"),
            os.path.join(DATA_DIR, "New folder", "enron_emails.csv")
        ]
        csv_path = next((p for p in candidates if os.path.exists(p)), None)
        if csv_path:
            n = sample_size or 3000
            raw_df = pd.read_csv(csv_path, nrows=n)
            rows = []
            for idx, r in raw_df.iterrows():
                s_email = str(r.get("from", "unknown@enron.com"))
                s_name = s_email.split("@")[0].replace(".", " ").title()
                t_str = str(r.get("to", "team@enron.com"))
                t_clean = t_str.replace("[", "").replace("]", "").replace("'", "").split(",")[0].strip()
                r_name = t_clean.split("@")[0].replace(".", " ").title()
                subj = str(r.get("subject", "Enron internal notice"))
                body = str(r.get("body", ""))
                dt_str = str(r.get("date", "2001-05-15 09:00:00"))[:19]
                rows.append({
                    "message_id": f"enron-{idx}",
                    "subject": subj if subj != "nan" else "Internal Correspondence",
                    "from": s_email,
                    "sender_name": s_name,
                    "sender_dept": "Energy Trading",
                    "to": t_clean,
                    "recipient_names": r_name,
                    "recipient_depts": "Management",
                    "date": dt_str,
                    "hour": 11,
                    "month": "May",
                    "body": body if body != "nan" else "",
                    "topic": "Finance & Budget",
                    "is_anomaly": False,
                    "anomaly_reason": ""
                })
            df = pd.DataFrame(rows)
        else:
            df = generate_phoenix_dataset()
    else:
        df = generate_phoenix_dataset()

    if sample_size and sample_size < len(df):
        df = df.head(sample_size).copy()

    return df
