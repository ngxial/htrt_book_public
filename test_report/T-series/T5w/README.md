# T5w — why there is no client-side log here

This directory holds only `t5_m.log`, the Server-side log. The Windows
worker's case log (`t5w-case_log.txt`) was not kept.

It is not needed for what this case shows. T5w interrupted the worker with
Ctrl+C three times during rendering, and the question it answered — and the
thing it unexpectedly turned up — are both properties of what the **Server**
recorded:

- the three `returned to pending` lines, at log lines 52, 93 and 130
- the summary at lines 270–274, where one machine occupies four rows

Every claim the book makes about T5w has been checked against this log line
by line. See [`../../findings/T5w_four_rows_one_machine.md`](../../findings/T5w_four_rows_one_machine.md).

The log was not regenerated after the fact. A fresh run would produce new
data, not a record of the run Appendix D describes.
