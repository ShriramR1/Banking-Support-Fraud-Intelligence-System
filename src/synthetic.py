import itertools
import random

import pandas as pd

from src import config

_AMOUNTS = ["₹499", "₹2,300", "₹7,800", "₹10,000", "₹18,500", "₹32,000", "₹64,000", "₹1,20,000"]
_CITIES = ["Dubai", "Singapore", "London", "Kuala Lumpur", "New York", "an unknown location"]

_TEMPLATES = {
    "Fraud": [
        "There is a debit of {amt} in my statement that I never authorised",
        "Someone withdrew {amt} from my account and I did not do it",
        "My card was used in {city} but I have not left the country",
        "I think my account is hacked, money of {amt} is gone",
        "A stranger asked for my OTP and now {amt} is missing",
        "I got a phishing link, clicked it, and {amt} was debited",
        "My phone lost network suddenly and then {amt} was transferred, is this a SIM swap?",
        "Several small payments keep appearing on my card that I did not make",
        "Please block my card immediately, there is a fraudulent charge of {amt}",
        "A caller pretending to be from the bank asked for my card PIN",
        "Unknown UPI collect request of {amt} was approved without my knowledge",
        "My debit card was cloned and used in {city}",
    ],
    "Loan": [
        "How do I check the status of my loan application?",
        "My home loan disbursement is delayed, what is going on?",
        "What documents are needed for a personal loan?",
        "Why is the interest on my car loan higher than quoted?",
        "Can I prepay part of my home loan without penalty?",
        "I was charged EMI twice for the same month",
        "What CIBIL score do I need for a business loan?",
        "How long does loan approval take for salaried applicants?",
        "I want to close my loan early, what is the foreclosure process?",
        "My loan was rejected and I want to know the reason",
        "Can I get a moratorium on my EMI because I lost my income?",
        "What is the maximum amount I can borrow for my studies?",
    ],
    "KYC": [
        "My KYC is pending and my account has been restricted",
        "How can I update my address in KYC?",
        "Video verification keeps failing on my phone",
        "Which documents are accepted as address proof?",
        "My PAN and Aadhaar details do not match, what should I do?",
        "When is my periodic KYC refresh due?",
        "I changed my mobile number and need to update it for KYC",
        "Why was my account frozen for missing KYC documents?",
        "Do NRIs need to redo KYC every year?",
        "Can I complete KYC without visiting the branch?",
        "I submitted my Aadhaar but it still shows KYC incomplete",
        "What is full KYC versus simplified KYC?",
    ],
    "Account Access": [
        "I cannot log in to net banking, it says my account is locked",
        "How do I reset my mobile banking password?",
        "My ATM PIN is blocked after wrong attempts",
        "The app does not show my latest transactions",
        "My NEFT payment has not reached the beneficiary yet",
        "How do I add a nominee or joint holder to my savings account?",
        "My salary has not been credited yet this month",
        "I want to close my savings account",
        "Cheque got bounced even though my balance was sufficient",
        "My fixed deposit matured but the money is not in my account",
        "Why is my account showing a negative balance?",
        "I am not receiving OTP on my registered mobile for login",
    ],
    "General": [
        "What are your branch timings?",
        "Hello, can someone help me?",
        "Thanks, that was helpful",
        "Where is the nearest branch to me?",
        "What is the customer care number?",
        "Do you have a savings account with a zero balance option?",
        "How can I give feedback about your service?",
        "Is the bank open on public holidays?",
        "Which languages does your support team speak?",
        "Tell me about your credit card offers",
        "Good morning",
        "What are the charges for a demand draft?",
    ],
}
_PREFIXES = ["", "", "Hi, ", "Hello, ", "Please help: ", "Urgent - ", "Sir/Madam, "]
_SUFFIXES = ["", "", ".", " Please help.", " Kindly advise.", " This is really worrying.", " Waiting for your reply."]


def generate_synthetic_queries(n_per_template: int = 3, seed: int = config.SEED) -> pd.DataFrame:
    """Expand templates with slot values and polite wrappers into labelled queries."""
    rng = random.Random(seed)
    rows = []
    for intent, templates in _TEMPLATES.items():
        for template in templates:
            for _ in range(n_per_template):
                text = template.format(amt=rng.choice(_AMOUNTS), city=rng.choice(_CITIES))
                text = rng.choice(_PREFIXES) + (text[0].lower() + text[1:] if rng.random() < 0.3 else text)
                text += rng.choice(_SUFFIXES)
                rows.append({"query_text": text.strip(), "intent": intent, "template": f"syn::{intent}::{template[:30]}"})
    return pd.DataFrame(rows).drop_duplicates("query_text").reset_index(drop=True)


if __name__ == "__main__":
    df = generate_synthetic_queries()
    df.to_csv(config.SYNTHETIC_CSV, index=False)
    print(f"Wrote {len(df)} synthetic queries to {config.SYNTHETIC_CSV}")
