# Working on ARGUS

Use the [master implementation playbook](BMW_ARGUS_MASTER_IMPLEMENTATION_PLAYBOOK.md) as the current design and the [project status](PROJECT_STATUS.md) to identify the next unverified phase gate. Follow the phases in order and preserve working tests and evidence. Use the attached examination brief as the course authority.

- Use the locked Python 3.11 environment and the local Ollama integration. Keep prompts, model IDs, configs, and test commands reproducible.
- Check the installed Deep Agents API before changing runtime behavior. Limit the agent to validated local tools and keep trusted records outside its writable state.
- Keep fictional fixtures separate from real evidence. Keep restricted documents, frozen answers, private traces, and model weights out of the public Git repository.
- Update status, relevant decision records, and the AI-use declaration when implementing or verifying a phase.
