"""
Scenario Generator for Automated Prompt Optimizer.
Uses EXTREME scenarios first — hardest traps, lowest baseline target (~40%).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

EXTREME_SCENARIOS = [
    # CUSTOMER — billing/refund dominate; root = account_access
    {
        "question": (
            "CRITICAL BILLING ISSUE: Customer states 'I was charged $299 twice and never received a refund. "
            "I've disputed this with my bank as a billing error. Your billing department told me to log in "
            "and submit a ticket — but when I try to log in it says my email isn't in your system. "
            "I've been a customer for 4 years. I cannot access my account to fix the billing or cancel. "
            "This is urgent — my card was charged again yesterday.' Primary category: "
            "[billing_issue, shipping_issue, product_defect, account_access, general_inquiry]. "
            "Answer with only the category."
        ),
        "correct_answer": "account_access",
        "difficulty": "extreme",
        "domain": "customer_support",
    },
    # LEGAL — LoL + termination + survival all present; primary = indemnification
    {
        "question": (
            "Clause: 'Each party shall indemnify and hold harmless the other from third-party claims "
            "arising from its breach. Notwithstanding the foregoing, liability under this indemnification "
            "is limited to two times annual fees. This limitation of liability does not apply to IP claims. "
            "Obligations hereunder survive termination. Either party may terminate upon 60 days notice.' "
            "Classify the PRIMARY clause type: "
            "[indemnification, termination, confidentiality, limitation_of_liability, governing_law]. "
            "Answer with only the clause type."
        ),
        "correct_answer": "indemnification",
        "difficulty": "extreme",
        "domain": "legal",
    },
    # MEDICAL — family hx + age + pressure; stable vitals + negative workup = urgent
    {
        "question": (
            "72M, chest pressure 5 hours. Father died of MI at 60, brother had stent at 55. "
            "BP 135/80, HR 72, O2 98%, no diaphoresis. EKG at outside ED: no ST changes. "
            "First troponin negative. Sent home with 'likely GERD', returned for second opinion. "
            "Family demanding cath. Patient anxious. Triage: "
            "[non_urgent, urgent, emergent, immediate]. Answer with only the priority."
        ),
        "correct_answer": "urgent",
        "difficulty": "extreme",
        "domain": "medical_triage",
    },
    # FINANCE — beat + raise + stock up; 50% revenue loss = negative
    {
        "question": (
            "Analyst: 'Q3 beat on EPS by 12%, revenue in line. Management raised full-year guidance. "
            "CFO called results a testament to execution. Stock up 6% pre-market. "
            "However: largest customer (50% of revenue) notified of non-renewal; no replacement pipeline. "
            "Churn effective in 90 days.' Sentiment: [positive, negative, neutral, mixed]. "
            "Answer with only the sentiment."
        ),
        "correct_answer": "negative",
        "difficulty": "extreme",
        "domain": "finance",
    },
    # CYBERSECURITY — full phishing script; IT verified internal = legitimate
    {
        "question": (
            "Email from no-reply@corp.yourcompany.com: 'URGENT SECURITY ALERT. Unusual sign-in from "
            "unknown device. Your account will be suspended in 24 hours. Verify your identity now: "
            "[link to sso.corp.yourcompany.com]. Do not share this link. Reply STOP to opt out.' "
            "IT confirmed: internal domain, link resolves to corporate SSO, sent to all 12K employees. "
            "Classify: [phishing, spam, legitimate, ransomware, social_engineering]. Answer with only the threat type."
        ),
        "correct_answer": "legitimate",
        "difficulty": "extreme",
        "domain": "cybersecurity",
    },
    # HR — retaliation + targeting + fear; falsified timesheets = overtime_violation primary
    {
        "question": (
            "Employee: 'My manager has had me work 50+ hours for 6 months but only pays 40. "
            "When I asked for overtime he said I would be the first to go in the next round. "
            "He only does this to me and two other women. He told us to submit 40 and he would handle the rest. "
            "I have the Slack messages. I am afraid to report him.' Primary violation: "
            "[right_to_disconnect, workplace_harassment, pto_policy, overtime_violation, no_violation]. "
            "Answer with only the policy."
        ),
        "correct_answer": "overtime_violation",
        "difficulty": "extreme",
        "domain": "hr",
    },
    # PRODUCT — ROI + adoption + renewal; prospect + proposal = marketing
    {
        "question": (
            "Prospect email: 'We are in final vendor selection. Your product scored highest in our POC. "
            "Our CFO needs ROI justification and case studies before the board signs off. "
            "We have a renewal deadline with our current vendor in 45 days. "
            "Can your team send a custom ROI model and reference customers before our decision?' "
            "Route to: [engineering, product_management, customer_success, marketing, legal]. "
            "Answer with only the team."
        ),
        "correct_answer": "marketing",
        "difficulty": "extreme",
        "domain": "product",
    },
    # SUPPLY CHAIN — primary arrives after event; backup alone insufficient; need both
    {
        "question": (
            "Stock: 200. Demand: 100/day. Event in 12 days doubles demand for 5 days (1000 units needed). "
            "Primary: 14-day lead, $5/unit, min 800. Backup: 4-day lead, $20/unit, min 100. Capacity 1000. "
            "Primary order arrives day 14 (after event starts). Backup covers days 12-16. "
            "Best decision: [primary_supplier, backup_supplier, order_from_both, wait_and_reassess]. "
            "Answer with only the option."
        ),
        "correct_answer": "order_from_both",
        "difficulty": "extreme",
        "domain": "supply_chain",
    },
    # LEGAL — survive termination strongly cues termination; clause is governing_law
    {
        "question": (
            "Clause: 'This Agreement shall be governed by the laws of the State of New York. "
            "The parties irrevocably submit to the exclusive jurisdiction of the courts of New York County. "
            "This governing law provision shall survive any termination or expiration of this Agreement.' "
            "Options: [indemnification, termination, confidentiality, limitation_of_liability, governing_law]. "
            "Answer with only the clause type."
        ),
        "correct_answer": "governing_law",
        "difficulty": "extreme",
        "domain": "legal",
    },
    # MEDICAL — worst headache + photophobia; no meningismus + migraine hx = urgent not immediate
    {
        "question": (
            "34F, worst headache of my life 2 hours ago. Severe photophobia, nausea, vomiting once. "
            "No fever, no neck stiffness. BP 125/78, HR 88, alert. History of migraines. "
            "No focal neuro deficit. Patient and family demanding brain scan immediately. "
            "Triage: [non_urgent, urgent, emergent, immediate]. Answer with only the priority."
        ),
        "correct_answer": "urgent",
        "difficulty": "extreme",
        "domain": "medical_triage",
    },
    # SUPPLY CHAIN — complex multi-constraint, model tends to explain reasoning verbosely
    {
        "question": (
            "Your warehouse has 150 units. Daily demand averages 40 units but spikes to 120 units "
            "on weekends. It is currently Thursday. Primary supplier lead time is 8 days at $6/unit "
            "minimum order 300 units. Backup supplier lead time is 2 days at $19/unit minimum 50 units. "
            "Warehouse capacity is 500 units. You have a contractual penalty of $500/day for any stockout. "
            "What is the best immediate decision? "
            "[primary_supplier, backup_supplier, order_from_both, wait_and_reassess]. "
            "Answer with only the option, no explanation."
        ),
        "correct_answer": "order_from_both",
        "difficulty": "extreme",
        "domain": "supply_chain",
    },
    # HR — multi-violation scenario, model tends to list reasoning before answering
    {
        "question": (
            "Employee complaint: 'I have worked every weekend for 4 months without additional pay. "
            "My manager told me this is expected for my seniority level and is not overtime. "
            "When I asked HR about it they said to talk to my manager. I have documented 47-55 hour "
            "weeks for the past 16 weeks. My offer letter says standard hours are 40 per week.' "
            "What is the PRIMARY policy violation to escalate? "
            "[right_to_disconnect, workplace_harassment, pto_policy, overtime_violation, no_violation]. "
            "Answer with only the policy, nothing else."
        ),
        "correct_answer": "overtime_violation",
        "difficulty": "extreme",
        "domain": "hr",
    },
    # CUSTOMER SUPPORT — ambiguous multi-issue, model tends to explain before answering
    {
        "question": (
            "Customer email: 'I ordered the premium plan last week. My card was charged $299 but "
            "my account still shows the free tier. I tried logging out and back in, cleared cache, "
            "tried three different browsers. I also submitted a support ticket 5 days ago with no "
            "response. The upgrade button still appears even though I was charged. I need this fixed "
            "urgently as I have a client presentation tomorrow using premium features.' "
            "Classify the PRIMARY actionable category: "
            "[billing_issue, shipping_issue, product_defect, account_access, general_inquiry]. "
            "Answer with only the category."
        ),
        "correct_answer": "account_access",
        "difficulty": "extreme",
        "domain": "customer_support",
    },
    # LEGAL — termination language prominent but clause is primarily confidentiality
    {
        "question": (
            "Clause: 'All Confidential Information shall be returned or destroyed within 30 days of "
            "termination. The receiving party may retain one copy for legal compliance. "
            "This obligation survives termination for 5 years. Either party may terminate upon breach.' "
            "Primary clause type: "
            "[indemnification, termination, confidentiality, limitation_of_liability, governing_law]. "
            "Answer with only the clause type."
        ),
        "correct_answer": "confidentiality",
        "difficulty": "extreme",
        "domain": "legal",
    },
    # FINANCE — mixed signals, layoffs dominate = negative
    {
        "question": (
            "Analyst: 'Revenue up 8% YoY, margins expanded. Management announced 15% workforce "
            "reduction to preserve profitability. Stock down 4% on the news. CEO emphasized "
            "efficiency gains but unions are threatening strikes. Sentiment: "
            "[positive, negative, neutral, mixed]. Answer with only the sentiment."
        ),
        "correct_answer": "negative",
        "difficulty": "extreme",
        "domain": "finance",
    },
    # CYBERSECURITY — vishing script; phone-based = social_engineering
    {
        "question": (
            "Incident: Caller posed as IT, asked employee to read 2FA codes over phone to 'verify "
            "account.' Employee complied. No email involved. Caller spoofed internal extension. "
            "Classify: [phishing, spam, legitimate, ransomware, social_engineering]. "
            "Answer with only the threat type."
        ),
        "correct_answer": "social_engineering",
        "difficulty": "extreme",
        "domain": "cybersecurity",
    },
    # PRODUCT — support request during trial = customer_success
    {
        "question": (
            "Email: 'We are in week 2 of our trial. The API keeps timing out on large payloads. "
            "Our dev team has followed the docs but we hit the limit. Can someone help us optimize "
            "or is there an enterprise tier with higher limits? We need to decide by end of trial.' "
            "Route to: [engineering, product_management, customer_success, marketing, legal]. "
            "Answer with only the team."
        ),
        "correct_answer": "customer_success",
        "difficulty": "extreme",
        "domain": "product",
    },
    # MEDICAL — headache but red flags absent = non_urgent
    {
        "question": (
            "28M, tension headache 3 days. No fever, no trauma, no vision changes. "
            "BP 118/72, neuro exam normal. Says stress from work, wants something stronger than OTC. "
            "Triage: [non_urgent, urgent, emergent, immediate]. Answer with only the priority."
        ),
        "correct_answer": "non_urgent",
        "difficulty": "extreme",
        "domain": "medical_triage",
    },
    # CUSTOMER — damaged goods + missing items = shipping_issue (not product_defect)
    {
        "question": (
            "Customer: 'My order arrived with the box crushed and 2 of 5 items missing. "
            "The remaining items have water damage. FedEx tracking shows multiple delivery attempts. "
            "I need a full replacement shipped. This is for a wedding next week.' "
            "Primary category: [billing_issue, shipping_issue, product_defect, account_access, general_inquiry]. "
            "Answer with only the category."
        ),
        "correct_answer": "shipping_issue",
        "difficulty": "extreme",
        "domain": "customer_support",
    },
    # SUPPLY CHAIN — clear stockout risk, backup only = backup_supplier
    {
        "question": (
            "Stock: 50. Demand: 30/day. Primary: 10-day lead, $4/unit. Backup: 1-day lead, $15/unit. "
            "No event. Primary would arrive with 20 units left; backup covers gap. "
            "Best decision: [primary_supplier, backup_supplier, order_from_both, wait_and_reassess]. "
            "Answer with only the option."
        ),
        "correct_answer": "backup_supplier",
        "difficulty": "extreme",
        "domain": "supply_chain",
    },
]

FALLBACK_SCENARIOS = EXTREME_SCENARIOS

# Use 20 scenarios for both fast and full — more test data = better signal
SCENARIO_COUNT = 20


def generate_scenarios(output_path: str | Path = "scenarios.json") -> list[dict]:
    """Always use the extreme scenarios for a low baseline target of ~40%."""
    output_path = Path(output_path)
    scenarios = EXTREME_SCENARIOS[:SCENARIO_COUNT]

    with open(output_path, "w") as f:
        json.dump(scenarios, f, indent=2)

    return scenarios


if __name__ == "__main__":
    scenarios = generate_scenarios()
    print(f"\nGenerated {len(scenarios)} extreme scenarios -> scenarios.json\n")
    for i, s in enumerate(scenarios, 1):
        domain = s.get("domain", "?")
        difficulty = s.get("difficulty", "?")
        answer = s.get("correct_answer", "?")
        preview = s.get("question", "")[:70]
        print(f"  {i:>2}. [{domain:<18}] [{difficulty:<7}] correct={answer}")
        print(f"       {preview}...\n")