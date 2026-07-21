# Quarantined evidence — proxy-bug test artifacts with empty identity

**Date**: 2026-07-21T19:04:01.927128+00:00
**Reason**: 4 evidence files with source="runtime" but empty competition_id, hand_id, table_id.
These are ad-hoc verification artifacts from the Table 81874 proxy-scaling bug investigation
(raise 1665 on stack 333, AMOUNT_EXCEEDS_STACK). They have no competition/table/hand provenance
and cannot be assigned to any release or season.

**Signature**: All 4 files have amount=1665.0, my_stack=333.0, competition_id="", hand_id="", table_id="".
**Action**: Moved from data/safety_guard/ to unblock the promotion gate's missing_context check.
**Integrity**: See SHA256SUMS for original file hashes.
