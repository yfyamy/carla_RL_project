# CARLA workspace instructions

- Exclude the `history` directory from searches, reads, and modifications. Access it only when the user explicitly asks.
- For each suspected bug, add a regression test and run it against the existing code before changing the implementation. Confirm it fails for the expected reason, then apply the fix and rerun the affected tests.
