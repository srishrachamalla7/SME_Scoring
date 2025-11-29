# Procurement Accessibility Analysis MVP

## Project Overview
This project is an Accessibility Analysis Engine designed for GoDiverse to identify barriers in public procurement tender documents that exclude SMEs. The solution processes tender text, detects high-barrier requirements (e.g., excessive financial thresholds, strict timelines), and calculates a Barrier Score to actionable recommendations.

## Technical Architecture: The Hybrid Approach

I implemented a two-tier architecture to balance **strict numerical precision** with **semantic understanding**.

### Tier 1: Rule-Based Deterministic Engine (MVP Core)
*   **Technology:** Python `re` (Regex), FastAPI.
*   **Purpose:** Delivers 100% accuracy on specific scoring thresholds.
*   **Why it's necessary:** The assessment rubric is strict (e.g., "> 10 years" is High Risk, "5 years" is Medium).
    *   *The Trade-off:* While Regex is "hard" and rigid, it is the only way to guarantee that "5 years" gets exactly 8 points and "10 years" gets 15 points without hallucination.

### Tier 2: Semantic Analysis Prototype (Advanced)
*   **Technology:** `sentence-transformers` (all-MiniLM-L6-v2), PyTorch.
*   **Purpose:** Detects barrier *meaning* rather than just keywords.
*   **The "Century" vs. "10 Years" Problem:**
    *   A pure Semantic model is powerful because it understands that "A Century" and "100 Years" are the same thing (which Regex would miss).
    *   *However*, semantic models often view "3 years" and "10 years" as mathematically similar (both are "time durations"). This makes them dangerous for the strict scoring required in this specific MVP.
    *   **Conclusion:** Tier 2 is included here as a prototype for capturing *context*, while Tier 1 handles the *scoring*.

## Installation & Usage

### Prerequisites
*   Python 3.8+
*   Dependencies: `fastapi`, `uvicorn`, `sentence-transformers`

### Setup
1.  Clone the repository.
2.  Install dependencies:
    ```
    pip install -r requirements.txt
    ```
3.  Run the API:
    ```
    uvicorn main:app 
    ```
    *Access Docs at: http://127.0.0.1:8000/docs*

## Key Endpoints
| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/analyze_tender` | **Tier 1 (Regex):** Returns official score, flagged phrases, and recommendation. |
| `GET` | `/analyze_given_tender` | **Tier 1 Batch:** Processes the full sample dataset using the Rule-Based engine. |
| `POST` | `/analyze_tender_tier2` | **Tier 2 (Semantic):** Returns semantic matches using vector embeddings. |
| `GET` | `/analyze_given_tender_tier2` | **Tier 2 Batch:** Processes the full sample dataset using the Semantic engine. |

## Future Roadmap: LLM Integration
To evolve this MVP into a production enterprise platform, I recommend:

1.  **Hybrid Scoring:** Combine Tier 1's numerical precision with Tier 2's semantic breadth.
2.  **LLM Validation (GPT-4/Claude):** Use an LLM as a validator to review flagged phrases and remove false positives.
3.  **Context-Aware Segmentation:** Implement dependency parsing to better handle compound sentences (e.g., multiple insurance requirements in one line) which currently challenge the semantic model.
