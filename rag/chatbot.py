"""
chatbot.py
----------
The "Ask AI" reasoning layer. Combines:
    1. RAG retrieval over the building knowledge base (rag/retrieval.py)
    2. Live ML outputs (predicted energy, anomaly flags) passed in by the
       caller (dashboard/app.py)
    3. Rule-based recommendations (rag/recommendation_engine.py)

into a single natural-language answer, in the same spirit as the example
in the project brief:

    "Energy usage increased by 18% because occupancy was high between
     2 PM and 6 PM. HVAC consumed 42% of total energy due to outdoor
     temperatures of 38C. Reducing the cooling setpoint schedule after
     6 PM could save approximately 9% energy."

LLM BACKEND
-----------
Two backends are supported, selected automatically:

    - "template" (default, always available): a deterministic,
      rule-driven natural-language generator. This is the backend used
      for the class submission/demo since it needs no API key and no
      internet access, consistent with this project's "simulation mode"
      design used throughout (see README -> Design Decisions).

    - "claude" (optional, bonus): if the ANTHROPIC_API_KEY environment
      variable is set, the assistant instead calls the real Claude API
      (via the `anthropic` Python SDK) with the retrieved context
      injected into the prompt, exactly matching the RAG prompt template
      described in the project brief. This demonstrates the swap-in
      path from a simulated to a production LLM without changing any
      other layer of the pipeline.
"""

import os
from rag.retrieval import Retriever
from rag.recommendation_engine import evaluate_rules

SYSTEM_PROMPT = (
    "You are an Energy Efficiency Advisor for a commercial building. "
    "Use only the retrieved context to answer. If the answer is not "
    "available in the context, say: \"I couldn't find enough information.\" "
    "Be concise, quantitative where possible, and actionable."
)


class EnergyAdvisorChatbot:
    def __init__(self):
        self.retriever = Retriever()
        self.backend = "claude" if os.environ.get("ANTHROPIC_API_KEY") else "template"

    # ------------------------------------------------------------------
    def answer(self, question, context_data=None, top_k=4):
        """
        question: user's natural language question
        context_data: optional dict with live sensor/ML readings, e.g.
            {
              "temperature_c": 38, "occupancy_count": 52,
              "hvac_runtime_pct": 42, "energy_kwh": 61.2,
              "predicted_kwh": 51.8, "avg_kwh": 45.0,
              "hour": 15, "is_weekend": False, "is_anomaly": False
            }
        """
        retrieved = self.retriever.retrieve(question, top_k=top_k)

        if self.backend == "claude":
            try:
                return self._answer_with_claude(question, retrieved, context_data), retrieved
            except Exception as e:
                # graceful fallback if API call fails for any reason
                print(f"[chatbot] Claude backend failed ({e}); falling back to template backend.")

        return self._answer_with_template(question, retrieved, context_data), retrieved

    # ------------------------------------------------------------------
    def _answer_with_claude(self, question, retrieved, context_data):
        import anthropic
        client = anthropic.Anthropic()

        context_text = "\n\n".join(f"[{r['source']}] {r['text']}" for r in retrieved)
        data_text = f"\nLive sensor/ML data: {context_data}" if context_data else ""

        message = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=400,
            system=SYSTEM_PROMPT,
            messages=[{
                "role": "user",
                "content": f"Context:\n{context_text}{data_text}\n\nQuestion: {question}",
            }],
        )
        return "".join(block.text for block in message.content if block.type == "text")

    # ------------------------------------------------------------------
    def _answer_with_template(self, question, retrieved, context_data):
        q_lower = question.lower()

        if not retrieved or retrieved[0]["score"] < 0.03:
            doc_summary = "I couldn't find enough information in the knowledge base to answer that precisely."
        else:
            doc_summary = self._summarize_chunks(retrieved[:3])

        # --- "Why was consumption high?" style questions ---
        if context_data and any(k in q_lower for k in ["why", "high", "increase", "spike"]):
            return self._explain_consumption(context_data, doc_summary)

        # --- "How can I reduce / save energy?" style questions ---
        if any(k in q_lower for k in ["reduce", "save", "lower", "optimi", "cut cost", "improve"]):
            rule_advice = ""
            if context_data:
                rules = evaluate_rules(
                    temperature_c=context_data.get("temperature_c", 25),
                    occupancy_count=context_data.get("occupancy_count", 0),
                    hvac_runtime_pct=context_data.get("hvac_runtime_pct", 0),
                    hour=context_data.get("hour", 12),
                    is_weekend=context_data.get("is_weekend", False),
                )
                rule_advice = " " + " ".join(rules)
            return (f"{doc_summary}{rule_advice}").strip()

        # --- anomaly-related questions ---
        if any(k in q_lower for k in ["anomaly", "abnormal", "unusual", "fault"]):
            if context_data and context_data.get("is_anomaly"):
                return (f"Yes — the current reading looks abnormal. Recorded consumption is "
                        f"{context_data.get('energy_kwh', '?')} kWh against a predicted "
                        f"{context_data.get('predicted_kwh', '?')} kWh for this hour. {doc_summary}")
            elif context_data:
                return (f"No anomaly is currently flagged; consumption ({context_data.get('energy_kwh', '?')} kWh) "
                        f"is within the expected range of the model's prediction "
                        f"({context_data.get('predicted_kwh', '?')} kWh).")
            return doc_summary

        # --- default: general knowledge-base Q&A ---
        return doc_summary

    # ------------------------------------------------------------------
    def _summarize_chunks(self, chunks, max_sentences=2):
        """Very light-weight extractive 'synthesis': pick the single most
        relevant chunk's best sentences, attributing the source. Kept
        short deliberately -- a real LLM backend would paraphrase this
        into fluent prose; the template backend favors precision over
        prose polish."""
        if not chunks:
            return "I couldn't find enough information."

        best = chunks[0]
        sentences = [s.strip() for s in best["text"].replace("\n", " ").split(".")
                     if len(s.strip()) > 20]
        sentences = [s for s in sentences if s.split()[0:1] != ["1"]]
        selected = sentences[:max_sentences]
        summary = ". ".join(selected).strip()
        if summary and not summary.endswith("."):
            summary += "."
        source_label = best["source"].replace(".pdf", "").replace("_", " ").title()
        return f"{summary} (Source: {source_label})" if summary else "I couldn't find enough information."

    def _explain_consumption(self, data, doc_summary):
        energy = data.get("energy_kwh")
        predicted = data.get("predicted_kwh")
        avg = data.get("avg_kwh")
        temp = data.get("temperature_c")
        occupancy = data.get("occupancy_count")
        hvac_pct = data.get("hvac_runtime_pct")

        parts = []
        if energy is not None and avg:
            pct_change = ((energy - avg) / avg) * 100 if avg else 0
            direction = "increased" if pct_change >= 0 else "decreased"
            parts.append(f"Energy usage {direction} by {abs(pct_change):.0f}% relative to the "
                         f"typical hourly average of {avg:.1f} kWh.")
        if occupancy is not None:
            parts.append(f"Occupancy was recorded at {occupancy} people during this period.")
        if hvac_pct is not None and energy:
            hvac_share = min(95, hvac_pct)  # runtime % used as a proxy for share of load
            parts.append(f"HVAC accounted for an estimated {hvac_share:.0f}% of total load "
                         f"with outdoor temperature at {temp}°C.")
        if hvac_pct is not None and hvac_pct > 40:
            parts.append("Reducing the cooling setpoint schedule after 6 PM could save "
                          "approximately 8-9% of HVAC energy (see HVAC Manual).")

        explanation = " ".join(parts) if parts else "No live sensor context was provided for this query."
        return f"{explanation} {doc_summary}".strip()


if __name__ == "__main__":
    bot = EnergyAdvisorChatbot()
    sample_context = {
        "temperature_c": 38, "occupancy_count": 52, "hvac_runtime_pct": 42,
        "energy_kwh": 61.2, "predicted_kwh": 51.8, "avg_kwh": 45.0,
        "hour": 15, "is_weekend": False, "is_anomaly": False,
    }
    ans, _ = bot.answer("Why was electricity consumption high yesterday?", sample_context)
    print("Q: Why was electricity consumption high yesterday?")
    print("A:", ans)
    print()
    ans2, _ = bot.answer("How can I reduce electricity cost?", sample_context)
    print("Q: How can I reduce electricity cost?")
    print("A:", ans2)
