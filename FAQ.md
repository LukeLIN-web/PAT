# FAQ

**The robot stays on the first subgoal, or the orchestrator's answers make no sense.**

Look for `out of memory` in the `llama-server` log. When the GPU runs out of memory, `llama-server` reports no error and keeps answering, but the answers are wrong. Lower `XLA_PYTHON_CLIENT_MEM_FRACTION` for π0.5 (`0.30` fits a 24 GB card next to `Q3_K_M`), close other programs that use the GPU, and restart `llama-server`.

**The arm keeps moving while it waits for a reply.**

A reply can take seconds. If your controller holds the last velocity command, send zero velocity before each `policy.infer(obs)`.
