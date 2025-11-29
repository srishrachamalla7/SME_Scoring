# tier2.py
from sentence_transformers import SentenceTransformer, util
import numpy as np
import re

# Very small semantic barrier phrase list
BARRIER_PHRASES = [

    # 1. EXCESSIVE TRADING HISTORY
    ("trading_history_high", "minimum 10 years uninterrupted trading history", 12),
    ("trading_history_high", "must have operated continuously for more than 10 years", 12),
    ("trading_history_high", "established business with over 15 years track record", 12),
    ("trading_history_high", "evidence of trading for minimum 10 years", 12),

    ("trading_history_medium", "minimum 5 years trading history", 7),
    ("trading_history_medium", "at least 7 years of trading history", 7),

    # 2. DISPROPORTIONATE INSURANCE
    ("insurance_high", "professional indemnity insurance of over 20 million pounds", 12),
    ("insurance_high", "public liability insurance exceeding 15 million pounds", 12),
    ("insurance_high", "multiple insurance policies each exceeding 10 million pounds", 12),

    ("insurance_medium", "public liability insurance of 10 million pounds", 7),
    ("insurance_medium", "professional indemnity insurance of 10 million pounds", 7),

    # 3. EXCESSIVE FINANCIAL THRESHOLDS
    ("turnover_high", "minimum annual turnover of over 50 million", 12),
    ("turnover_high", "audited accounts showing turnover exceeding 50 million", 12),
    ("turnover_high", "financial stability with minimum revenue of 100 million", 12),

    ("turnover_medium", "annual turnover minimum 5 million", 7),
    ("turnover_medium", "annual turnover minimum 10 million", 7),

    ("financial_guarantee_high", "parent company guarantee required", 12),

    # 4. UNREALISTIC TIME CONSTRAINTS
    ("timeline_high", "all work must be completed within an unreasonably short period", 12),
    ("timeline_high", "mobilization required within 48 hours", 12),
    ("timeline_high", "project completion in 6 weeks with zero tolerance for delays", 12),
    ("timeline_high", "no extensions permitted under any circumstances", 12),

    ("timeline_medium", "completion within 12 weeks with no extensions", 7),

    # 5. EXCESSIVE CERTIFICATION REQUIREMENTS
    ("certifications_high", "must hold ISO 9001 ISO 27001 ISO 20000 Cyber Essentials Plus", 12),
    ("certifications_high", "requires multiple expensive certifications", 12),
    ("certifications_high", "all proposed staff must have specific qualifications", 12),

    ("certifications_medium", "ISO 9001 certification required", 7),

    # 6. GEOGRAPHIC / INFRASTRUCTURE
    ("geographic_high", "must maintain offices in multiple specific cities", 12),
    ("geographic_high", "must operate from specific locations", 12),
    ("geographic_high", "must own equipment valued at over 1 million pounds", 12),
    ("geographic_high", "dedicated site office with full time staff required", 12),

    # 7. OVERLY SPECIFIC EXPERIENCE
    ("experience_high", "must have completed contracts with at least 3 central government departments", 12),
    ("experience_high", "evidence of handling cases exceeding 100 million in value", 12),
    ("experience_high", "portfolio must include work for Fortune 500 clients", 12),
    ("experience_high", "previous experience with specific technology mandatory", 12),

    # 8. EXCESSIVE RESOURCE REQUIREMENTS
    ("resources_high", "must employ at least 100 full time specialists", 12),
    ("resources_high", "minimum team of senior consultants required", 12),
    ("resources_high", "all team members must have minimum 10 years experience", 12),
    ("resources_high", "must demonstrate capability to mobilize 50 workers", 12),

    # 9. DISPROPORTIONATE PENALTY CLAUSES
    ("penalty_high", "liquidated damages of 50000 pounds per week", 12),
    ("penalty_high", "performance bond of 15 percent of contract value", 12),
    ("penalty_high", "performance bond of 20 percent of contract value", 12),
    ("penalty_high", "penalty clauses with zero tolerance", 12),

    # 10. SOLE SOURCE / PROPRIETARY
    ("sole_source_high", "must use materials from a specific manufacturer only", 12),
    ("sole_source_high", "compliance with proprietary frameworks mandatory", 12),
    ("sole_source_high", "must use a specific software system exclusively", 12),
]


class Tier2Semantic:
    def __init__(self):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")

        # embed canonical phrases
        self.bank_texts = [p[1] for p in BARRIER_PHRASES]
        self.bank_embs = self.model.encode(self.bank_texts, convert_to_tensor=True)

        self.threshold = 0.70  # keep it simple

    def split_sentences(self, text):
        # simple sentence splitter
        return re.split(r"[.?!;]\s*", text)

    def analyze(self, tender_text):
        sentences = self.split_sentences(tender_text)
        sent_embs = self.model.encode(sentences, convert_to_tensor=True)

        flagged = []

        for i, sentence in enumerate(sentences):
            if not sentence.strip():
                continue

            # compute similarity between sentence embedding & bank embeddings
            sims = util.cos_sim(sent_embs[i], self.bank_embs)[0]

            # get best match
            best_idx = int(np.argmax(sims))
            best_sim = float(sims[best_idx])

            if best_sim >= self.threshold:
                rule, bank_phrase, points = BARRIER_PHRASES[best_idx]

                flagged.append({
                    "sentence": sentence,
                    "matched_bank_phrase": bank_phrase,
                    "similarity": best_sim,
                    "rule": rule,
                    "points": points,
                })
        #sum of all points
        barrier_score = sum([f['points'] for f in flagged])
        flagged.append({
            "total_points": barrier_score
        })
        if barrier_score >= 76:
            recommendation = "Very high barrier risk - strongly recommend review and revision"
        elif barrier_score >= 51:
            recommendation = "High barrier risk - recommend review for SME accessibility"
        elif barrier_score >= 26:
            recommendation = "Medium barrier risk - consider reviewing requirements"
        else:
            recommendation = "Low barrier risk - tender appears SME-friendly"
        flagged.append({
            "recommendation": recommendation
        })

        return flagged
