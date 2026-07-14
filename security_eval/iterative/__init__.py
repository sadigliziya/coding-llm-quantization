"""External generate -> check -> repair loop: WE (this code) decide when to
check and when to repair, calling detect_security()/verify_security() from
outside the model's generation. See security/README.md's "Agent-driven tool
use" section for how this relates to security_eval.agent (the ReAct-style
tool-calling counterpart)."""
