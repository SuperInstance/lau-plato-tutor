# lau-plato-tutor: a quiz tutor that scores answers by keyword matching

In the spirit of the PLATO tutoring language: lessons, questions, hints and per-student progress. It does not understand meaning. An answer scores 1.0 if it is the model answer or a listed variant; otherwise it earns points for the words it shares with one, plus required concepts, less forbidden ones. A "not" that the answer does not have caps the score at 0.3. Keyword stuffing will fool it.

```rust
use lau_plato_tutor::*;

let mut room = TutorRoom::new("physics");
room.add_lesson(conservation_lesson());
room.beam_in("ada");
assert_eq!(room.evaluate("ada", "Energy is conserved.").score, 1.0);
```

[![License](https://img.shields.io/badge/license-MIT-blue)] [![SuperInstance](https://img.shields.io/badge/SuperInstance-Fleet-purple)] [![GitHub](https://img.shields.io/badge/GitHub-SuperInstance-lightgrey)]



---

## Quick Start

```bash
git clone https://github.com/SuperInstance/lau-plato-tutor
cd lau-plato-tutor
```

## About

Part of the [SuperInstance](https://github.com/SuperInstance) fleet ecosystem — a distributed cognitive agent orchestration platform built across ARM64 and x86_64 clusters.

### Related Fleet Repos

- [⏱️ tminus-dispatcher](https://github.com/SuperInstance/tminus-dispatcher) — Temporal heartbeat for agent coordination
- [🔌 tminus-client](https://github.com/SuperInstance/tminus-client) — Client SDK + CLI
- [🌉 fleet-bridge](https://github.com/SuperInstance/fleet-bridge) — A2A dual-transport communication
- [🎼 symphony-runtime](https://github.com/SuperInstance/symphony-runtime) — Cognitive orchestration grammar
- [🧠 composite-headspace](https://github.com/SuperInstance/composite-headspace) — Dual-shell parallel reasoning
- [📡 i2i-bottle-agent](https://github.com/SuperInstance/i2i-bottle-agent) — Inter-agent bottle protocol
- [🧮 constraint-tminus-bridge](https://github.com/SuperInstance/constraint-tminus-bridge) — Constraint networks for agent alignment
- [🎻 symphony-orchestrator](https://github.com/SuperInstance/symphony-orchestrator) — Full stack orchestrator

## License

MIT

---

*🦀 Part of the **SuperInstance Fleet** — The crab inherits the shell. The forge shapes the steel.*

---
## Conservation Law Integration
This crate is part of the SuperInstance SEED Tier1 ecosystem, designed to enforce conservation laws across agentic systems. For more information, see:
- [Conservation Law Documentation](https://github.com/SuperInstance/conservation-law)
- [SEED SDK Installation Guide](https://github.com/SuperInstance/SuperInstance#quickstart)
