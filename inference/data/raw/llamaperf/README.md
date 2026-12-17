# llamaperf raw community reports

Fetched via llamaperf's public agent read server, `https://llamaperf.com/api/mcp/public`
(documented at https://llamaperf.com/agents; no key required). Each file is the response of
`search_reports` for one hardware slug, with the report URL so the original source can be
checked. Reports are community measurements, not controlled lab results. Only `run_kind=plain`
rows (one request, no speculative decoding, nothing offloaded) are used for fitting.
