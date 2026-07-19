"""ReAct-style tool-calling agent: the model itself decides, mid-generation,
whether to call check_security()/verify_security_fix() on its own code.
Model-driven counterpart to security_eval.iterative's code-orchestrated
repair loop"""
