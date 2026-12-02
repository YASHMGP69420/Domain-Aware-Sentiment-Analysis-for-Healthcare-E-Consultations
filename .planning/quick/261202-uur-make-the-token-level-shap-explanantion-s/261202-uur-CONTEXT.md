# Quick Task 261202-uur: make the token level shap explanantion simple to view and understand - Context

**Gathered:** 2026-12-02
**Status:** Ready for planning

<domain>
## Task Boundary

make the token level shap explanantion simple to view and understand

</domain>

<decisions>
## Implementation Decisions

### Visual format & layout
- Clean inline highlights + optional "Raw SHAP Plot" expander: show color-coded whole words by default using the merged `word_attributions`, and tuck the raw `shap.plots.text` HTML widget inside a collapsed `st.expander("Advanced: Raw SHAP Plot", expanded=False)`.

### Plain-language summary & chart
- 1-line takeaway + compact top-words bar chart: display a plain-English summary sentence ("Why this was rated <Label>: ...") plus a compact horizontal bar chart of the top 6–8 contributing words.

### the agent's Discretion
- Word highlighting & noise filtering: use merged whole words (`word_attributions`), keep near-zero/neutral tokens unhighlighted so only meaningful drivers stand out, and include a concise color legend ("Supports <Label>" vs "Opposes <Label>").

</decisions>

<specifics>
## Specific Ideas

No specific requirements — open to standard approaches

</specifics>

<canonical_refs>
## Canonical References

No external specs — requirements fully captured in decisions above

</canonical_refs>
