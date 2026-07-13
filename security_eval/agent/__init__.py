"""ReAct-style tool-calling agent: the MODEL decides, during generation,
whether and which security tools (check_security, verify_security_fix -
see inference_server/agent_tools.py) to call on its own code. See
security/README.md's "Agent-driven tool use" section for how this relates
to security_eval.iterative (the code-orchestrated repair-loop counterpart)."""
