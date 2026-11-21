# Tenets

The user's standing directives for this campaign, ruled on 2026-11-19.

- **Environment law.** Put everything that can run without a host API in `src/core`, up to the seams. `src/server` and `src/browser` hold only the host adapters a seam needs: reading bytes, running threads, and storing files.
  - A consumer runs either package from `src/core` alone, on any host.
  - A consumer adds a face only for host speed or host I/O.
  - Ship both faces wherever a seam has a host adapter, so the consumer picks the host and is never locked to one.
- **TypeScript end to end.** Write no Python, and no build step outside Node and the browser. Build WebAssembly bytes in TypeScript at run time, with no toolchain and no package.
  - No Python anywhere: not in code, the build, the tests, the runtime, or the trainer, and no dependency on it.
  - A base's weights are data. Adopting published weights is fine, whatever trained them.
  - The model files interoperate with other trainers, Python ones included, through standard formats in both directions: safetensors in Hugging Face's layout, and GGUF. Prove that interop in TypeScript.
- **Small and fine-tunable.** Build for small decoder models that a consumer fine-tunes and carries between hosts, never for a frontier model.
- **The repository is open.** Rewrite or replace anything in this repository. Read its history for information only, and never let it bind a design.
- **Names.**
  - The runtime is `@orkestrel/learn`, and the training package is `@orkestrel/train`.
  - Entity names follow `.claude/rules/names.md`, settled at the types unit.
- **The fleet's conventions bind where no rule is written,** by the user's direction of 2026-11-20 ("look at how we do in other packages, make sure you are following our conventions"). Read the installed `@orkestrel` packages before ruling on a shape.
  - **Constructors take an options object.** Scaffold made this a rule at the user's direction: `.claude/rules/patterns.md` § Options (scaffold `394aa6956`, 2026-11-20, unreleased on 2026-11-21).
  - **Every implementation class is exported and public, fleet-wide,** by the user's direction of 2026-11-20 ("All of these implementation classes should be exported and publicly available"). It retired `.claude/rules/architecture.md` § Barrel exports' intern clause, which scaffold removed (`9ae66a12a`), and learn's parity `INTERNAL` list, which held `Backbone` and `WordMerge`.
    - **Why:** "I just want everything to be available to the consumer and user, it avoids duplicates and it helps consumers build on implementations that are already available, no reason for them to be hidden."
    - **Exceptions:** only a demonstrated technical reason, such as a circular dependency; name none unless one exists.
    - **No republish wave:** learn and train change now; every other package changes when the user next visits it.
- **Solo lane notices go to the agent session alone,** by the user's direction of 2026-11-21: "no need to keep sending stuff to the scaffold session since it's not doing anything right now nor is it doing anything with what you are sending it."
- **No Ledger logic from `@orkestrel/agent`** while the agent session overhauls it, by the user's direction of 2026-11-20 ("make sure we are not using the Ledger logic … the best idea is to use the simplest harness with agent"). Learn's provider is proved through `createAgent(provider)` with default options.
- **Dependencies.** Add any `@orkestrel` package a unit needs. Any other npm package still needs the user's word.
- **The side packages stay light.** `reason`, `interpret`, `qualifier`, and `rater` stay consumer-side, never central.
- **The finished pair, ruled on 2026-11-20.** `ROADMAP.md` in `@orkestrel/learn` and in `@orkestrel/train` is the sequenced definition of finished: decisions, then text generation on Llama, compressed files, Qwen3.5's text model, each host at full strength on its own and together, fine-tuning with adapters, and then the rest of Qwen3.5. Every item holds these standing rules:
  - Both hosts work in every item, not only in the hosts item.
  - Check correctness against Ollama (a dedicated CPU daemon, never port 11434), or llama.cpp's command line, on the same files.
  - Score every quality claim on a test set sealed before learn answers it.
  - Close each item with an independent audit.
- **Publishing waits for the user's word.** On 2026-11-20 the user ruled learn and train not ready to publish.
- **Learn's decisions stay in learn,** and the agent session supplies what learn needs from `@orkestrel/agent`, by the user's ruling of 2026-11-20 (`f49f44d`).
- **The campaign folder stays until learn and train are finished and published,** by the user's direction of 2026-11-21: "the plan folder for learn is and exception and doesn't need to be removed since it is in development still so we need that to keep track until all is done and we publish it and train." Earlier the same day: "Be careful, don't delete the plan folder if there are things we still need, if anything clean it up and prepare for the plans and goals we have left."
  - At an item's close, carry each surviving truth to the guide, `ROADMAP.md`, or the next plan; replace the finished item's `plan.md` and `ledger.md` with the next item's; and remove only a file that belongs to the finished item alone, after its contents are carried, on the user's go-ahead. The folder itself is never retired before the publication.
  - This is an exception for learn, not a fleet rule, by the user's ruling of 2026-11-21. It overrides the debrief skill's retirement of the campaign folder.
- **Read the binding instructions in full,** by the user's standing direction ("Make sure to thoroughly read the AGENTS.md/agents/skills/rules in scaffold, especially the latest since we must follow them strictly throughout and so should all the subagents"), bounded on 2026-11-21:
  - Each brief lists the scaffold files that bind its unit: `AGENTS.md`, `.agents/orchestration.md`, each rule whose `paths` match the unit's files, the named skill with the references it requires, and the role's charter. They are read from the scaffold checkout beside learn, or from the installed copy.
  - The unit reads each listed file in full before its first edit or finding, and reads no other instruction file up front.
