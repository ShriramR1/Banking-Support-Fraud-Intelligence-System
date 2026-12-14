_PRIORITY = {"Urgent": 0, "High": 1, "Normal": 2}


def suggest_actions(intent: str, risk: dict, entities: dict, qa_hint: str | None = None) -> list:
    """Return an ordered list of {'action', 'priority', 'reason'} dicts."""
    level, signals, out = risk["level"], set(entities.get("signals", [])), []

    def add(action, priority, reason):
        if all(a["action"] != action for a in out):
            out.append({"action": action, "priority": priority, "reason": reason})

    if intent == "Fraud":
        if level == "High":
            add("Block card / freeze UPI & net banking access", "Urgent", "Policy §4.2: block within 30 minutes of request")
            add("Escalate to fraud investigation team", "Urgent", "Policy §5: High risk requires immediate escalation")
        else:
            add("Confirm the transaction details with the customer", "High", "Verify before blocking to avoid false positives")
            add("Escalate to a senior agent for review", "High", "Policy §5: Medium risk needs senior review")
        add("Raise a dispute / chargeback ticket", "High", "Policy §7: start chargeback process")
        if signals & {"sim_swap", "account_takeover"}:
            add("Suspend digital banking and reset credentials", "Urgent", "Possible SIM swap / account takeover")
            add("Advise customer to file an FIR / cybercrime report", "High", "Policy §6 mandatory action")
        if "otp_phishing" in signals:
            add("Remind customer never to share OTP, PIN or CVV", "Normal", "Phishing / vishing indicators")
        add("Inform customer about zero-liability window (report within 3 working days)", "Normal", "Policy §3.2")
    elif intent == "KYC":
        add("Share the KYC document checklist for the account type", "High", "KYC Policy §2")
        add("Offer V-CIP video KYC link or branch visit", "Normal", "KYC Policy §5")
        if level != "Low":
            add("Check document verification status; escalate if pending > 48 hours", "High", "Restricted/frozen account risk")
    elif intent == "Loan":
        add("Look up the loan application / account status", "High", "Give the customer a concrete status")
        add("Share applicable eligibility, timeline or foreclosure details", "Normal", "Loan Processing Policy")
        if level != "Low":
            add("Connect the customer to a relationship manager", "High", "Sensitive loan case (restructuring / duplicate EMI)")
    elif intent == "Account Access":
        add("Verify customer identity before any credential reset", "High", "Prevent account takeover")
        add("Guide the customer through the reset / recovery flow", "Normal", "Self-service resolution")
        if level != "Low":
            add("Suspend access and escalate to the fraud team", "Urgent", "Access issue with fraud signals")
    else:
        add("Answer from the FAQ or route to the right department", "Normal", "General enquiry")
    if qa_hint:
        add(f"Historical best practice: {qa_hint}", "Normal", "From the most similar resolved QA case")
    return sorted(out, key=lambda a: _PRIORITY[a["priority"]])
