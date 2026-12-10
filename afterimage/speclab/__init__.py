"""speclab: a test bench for speculative-decoding planners.

The bench separates the two things a speculation method changes:

* **acceptance**: how many tokens one pass of the target model commits. Under
  greedy decoding this is fully determined by the draft tree a method builds
  and the target's own greedy text, so it can be computed exactly by
  replaying methods against a target corpus recorded once (mode R), or by
  running real tree-attention verification on a resident target (mode E).
* **time**: what those passes, the draft calls and the planner cost on a
  given machine, from a measured (or explicitly assumed) cost profile.

Every planner shares one tree type, one draft oracle and one verifier, so
differences between methods come from the planner only. See
paper/paper2-speculation/TEST_FRAMEWORK.md for the protocol this implements.
"""
